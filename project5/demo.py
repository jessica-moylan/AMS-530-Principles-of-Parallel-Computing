# from mpi4py import MPI
import argparse
import numpy as np
from mpi4py import MPI

parser = argparse.ArgumentParser()
parser.add_argument("dims", nargs=3, type=int, metavar=("px", "py", "pz"))
parser.add_argument("--periodic", action="store_true")
args = parser.parse_args()

# Constants
N = 128
h = 1 / (N - 1)
c = 1
dt = h / 2
lam = (c * dt) / h
t = 4
nsteps = 1016

# Slabs: only cut across one dimension (cut across the x coord)
# Pencil: cut across two dimensions (cut evenly across both x and y coords)
# Cube: cut across all three dimensions (cut ev/enly across x, y, and z coords)

# Call this to split a dimension among processors
def split_dimension(N, processors, rank):
    # start_index --------- left_index + base_size 
    #             base_size
    base_size = N // processors
    left_index = rank * base_size
    return left_index, left_index + base_size

def share_information(arr, cart, buffers, x_previous, x_next, y_previous, y_next, z_previous, z_next):
    # Exchange information with neighbors in all three dimensions
    # buffers holds preallocated (send_hi, send_lo, recv_lo, recv_hi) for each axis,
    # so no memory is allocated inside the timed loop

    # x Axis
    send_hi, send_lo, recv_lo, recv_hi = buffers[0]
    send_hi[:] = arr[-2, :, :]
    cart.Sendrecv(send_hi, dest=x_next, sendtag=0,
                  recvbuf=recv_lo, source=x_previous, recvtag=0)
    if x_previous != MPI.PROC_NULL:
        arr[0, :, :] = recv_lo

    send_lo[:] = arr[1, :, :]
    cart.Sendrecv(send_lo, dest=x_previous, sendtag=1,
                  recvbuf=recv_hi, source=x_next, recvtag=1)
    if x_next != MPI.PROC_NULL:
        arr[-1, :, :] = recv_hi

    # y Axis
    send_hi, send_lo, recv_lo, recv_hi = buffers[1]
    send_hi[:] = arr[:, -2, :]
    cart.Sendrecv(send_hi, dest=y_next, sendtag=2,
                  recvbuf=recv_lo, source=y_previous, recvtag=2)
    if y_previous != MPI.PROC_NULL:
        arr[:, 0, :] = recv_lo

    send_lo[:] = arr[:, 1, :]
    cart.Sendrecv(send_lo, dest=y_previous, sendtag=3,
                  recvbuf=recv_hi, source=y_next, recvtag=3)
    if y_next != MPI.PROC_NULL:
        arr[:, -1, :] = recv_hi

    # z Axis
    send_hi, send_lo, recv_lo, recv_hi = buffers[2]
    send_hi[:] = arr[:, :, -2]
    cart.Sendrecv(send_hi, dest=z_next, sendtag=4,
                  recvbuf=recv_lo, source=z_previous, recvtag=4)
    if z_previous != MPI.PROC_NULL:
        arr[:, :, 0] = recv_lo

    send_lo[:] = arr[:, :, 1]
    cart.Sendrecv(send_lo, dest=z_previous, sendtag=5,
                  recvbuf=recv_hi, source=z_next, recvtag=5)
    if z_next != MPI.PROC_NULL:
        arr[:, :, -1] = recv_hi


def main(dims, periodic):
    # Make a 3D grid
    cart = MPI.COMM_WORLD.Create_cart(dims, periods=[periodic]*3, reorder=False)

    # Make sure the number of ranks matches the requested grid
    assert cart.Get_size() == dims[0] * dims[1] * dims[2]

    # Allow each processor to know its coordinates in the 3D grid
    coords = cart.Get_coords(cart.Get_rank())

    # define boundries of each cell
    x_start, x_end = split_dimension(N, dims[0], coords[0])
    y_start, y_end = split_dimension(N, dims[1], coords[1])
    z_start, z_end = split_dimension(N, dims[2], coords[2])

    # Calculate the initial value
    x = np.arange(x_start, x_end) * h
    y = np.arange(y_start, y_end) * h
    z = np.arange(z_start, z_end) * h    

    # Broadcasting or meshgrid creates 3D arrays in (x, y, z) order
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    phi = np.sin(np.pi * X) * np.sin(np.pi * Y) * np.sin(np.pi * Z)

    shape = (len(x) + 2, len(y) + 2, len(z) + 2) # allocate space for ghost
    internal_location = (slice(1, -1), slice(1, -1), slice(1, -1)) # find value of internal (u_ijk) and disregard the ghost cells

    # Allocate three time levels and load initial wave values into the owned interior
    u = np.zeros(shape)
    u_past = np.zeros(shape)
    u_future = np.zeros(shape)

    u[internal_location] = phi

    # Preallocate the message buffers for wach axis
    plane_shapes = [(shape[1], shape[2]), (shape[0], shape[2]), (shape[0], shape[1])]
    buffers = [[np.empty(s) for _ in range(4)] for s in plane_shapes]

    # determine what is next to current cell
    x_previous, x_next = cart.Shift(0, 1)
    y_previous, y_next = cart.Shift(1, 1)
    z_previous, z_next = cart.Shift(2, 1)

    # Set up timing
    tcommunication = 0
    tcomputation = 0
    cart.Barrier()
    tstart = MPI.Wtime()

    for step in range(1, nsteps + 1):
        tcommunication_start = MPI.Wtime()
        share_information(u, cart, buffers, x_previous, x_next, y_previous, y_next, z_previous, z_next)
        tcommunication += MPI.Wtime() - tcommunication_start

        tcomputation_start = MPI.Wtime()
        laplacian = (
            u[2:, 1:-1, 1:-1] + u[:-2, 1:-1, 1:-1] +
            u[1:-1, 2:, 1:-1] + u[1:-1, :-2, 1:-1] +
            u[1:-1, 1:-1, 2:] + u[1:-1, 1:-1, :-2] -
            6.0 * u[internal_location]
        )

        if step == 1:
            u_future[internal_location] = u[internal_location] + 0.5 * (lam**2) * laplacian
        else:
            u_future[internal_location] = 2.0 * u[internal_location] - u_past[internal_location] + (lam**2) * laplacian

        if not periodic:
            for d in range(3):
                if coords[d] == 0:
                    idx = [slice(None)] * 3
                    idx[d] = 1
                    u_future[tuple(idx)] = 0.0
                if coords[d] == dims[d] - 1:
                    idx = [slice(None)] * 3
                    idx[d] = -2
                    u_future[tuple(idx)] = 0.0

        # Update Values
        u_past, u, u_future = u, u_future, u_past

        tcomputation += MPI.Wtime() - tcomputation_start

    # Only care about the worst case
    total_time_max = MPI.COMM_WORLD.allreduce(MPI.Wtime() - tstart, op=MPI.MAX)
    communication_time_max = MPI.COMM_WORLD.allreduce(tcommunication, op=MPI.MAX)
    computation_time_max = MPI.COMM_WORLD.allreduce(tcomputation, op=MPI.MAX)

    # Used to see if we are getting numbers close to the expected result (using serial)
    checksum = cart.allreduce(float((u[internal_location]**2).sum()), op=MPI.SUM)

    if not periodic:
        t_final = nsteps * dt  # = 4.0
        u_exact = np.cos(np.sqrt(3) * np.pi * t_final) * phi
        local_err = np.max(np.abs(u[internal_location] - u_exact))
        max_err = cart.reduce(local_err, op=MPI.MAX, root=0)

    if cart.rank == 0:
        print(f"Grid: {dims[0]}x{dims[1]}x{dims[2]} | Periodic: {periodic}")
        print(f"Total Time T(p): {total_time_max:.4f} s")
        print(f"Max Computation:     {computation_time_max:.4f} s ({100 * computation_time_max / total_time_max:.1f}%)")
        print(f"Max Communication:   {communication_time_max:.4f} s ({100 * communication_time_max / total_time_max:.1f}%)")
        print(f"Checksum:        {checksum:.15e}")
        if not periodic:
            print(f"Max Error:       {max_err:.3e}")

if __name__ == "__main__":
    main(args.dims, args.periodic)
