# Project 5 Question 1:

## Project Description

Goal: How can you use parallel computing to solve the 3D wave equation over the unit cube with a speed of 1. Additionally, how does splitting up the problem into different cases, using slabs, pencils, and cubes change how quickly the problem can be solved?


## Program Structure

Files included on this project
- [wave_equation.py](/project5/wave_equation.py): The source code for the solving the wave equation

- [wave3d_small_2466665.txt](/project5/wave3d_small_2466665.txt): Output file that gives the results for each case for processors 1, 8, 64 including the periodic case. The output includes the total run time, max communication time, max computation time, checksum (for making sure our results are consistant), and max error (for non-periodic cases)

- [wave3d_512_2466660.txt](/project5/wave3d_512_2466660.txt): Output file that gives the results for the case where processors = 512. The output includes the total run time, max communication time, max computation time, checksum (for making sure our results are consistant), and max error 

- [low_processor_tests.slurm](/project5/low_processor_tests.slurm): The bash script submitted to Seawulf (with `sbatch low_processor_tests.slurm`) that started the program for testing cases with processors = 1, 8, and 64

- [high_processor_tests.slurm](/project5/high_processor_tests.slurm): The bash script submitted to Seawulf (with `sbatch high_processor_tests.slurm`) that started the program for testing cases with processors = 512


## Code Analysis
The Puesdocode:
```
CONSTANTS: N = 128, h = 1 / (N - 1), c = 1, dt = h / 2, lam = (1 * dt) / h, nsteps = 1016

FUNCTION split_dimension(N, num_procs, rank):
  chunk_size = N // num_procs
  start = rank * chunk_size
  RETURN start, start + chunk_size

FUNCTION share_information(u, cart, buffers, neighbors):
  FOR each axis (x, y, z):
    # Exchange upper boundary with next neighbor and lower boundary with previous neighbor
    copy u's upper interior than send it to the next highest processor
    Sendrecv(send_hi -> next_rank, recv_lo <- prev_rank)
    IF prev_rank != PROC_NULL: 
        copy recv_lo -> u's lower ghost face

    copy u's lower interior than send it to the previous processor
    Sendrecv(send_lo -> prev_rank, recv_hi <- next_rank)
    IF next_rank != PROC_NULL: 
        copy recv_hi -> u's upper ghost face

FUNCTION main(dims = (px, py, pz), periodic):
  # Setup topology and local grid slice
  cart = create 3D grid of size dims with periodicity = periodic
  coords = grid coordinates in cart

  (x0, x1) = split_dimension(N, px, coords.x)
  (y0, y1) = split_dimension(N, py, coords.y)
  (z0, z1) = split_dimension(N, pz, coords.z)

  build local coordinates x, y, z (scaled by h) and initial wave phi = sin(pi*X)*sin(pi*Y)*sin(pi*Z)
  allocate 3D arrays u, u_past, u_future with +2 ghost cells on each axis
  set u interior = phi
  initialize u_past and u_future to 0
  preallocate face send/receive buffers for x, y, z

  # Time-stepping loop
  barrier across all ranks; start timer; t_communication = 0, t_computation = 0

  FOR step = 1 TO nsteps+1:
    start communication timer
    share_information(u, cart, buffers, neighbors)
    add elapsed time to t_communication

    start computation timer
    laplacian = sum of 6 neighbor cells in u - 6 * u_interior
    IF step == 1:
      u_future_interior = u_interior + 0.5 * (lam^2) * laplacian
    ELSE:
      u_future_interior = 2 * u_interior - u_past_interior + (lam^2) * laplacian

    IF NOT periodic:
      set outer boundary slices of u_future along x, y, z to 0

    rotate references: (u_past, u, u_future) = (u, u_future, u_past)
    add elapsed time to t_computation

  # Gather metrics and report from rank 0
  get global max total time, max t_comm, and max t_computation across all ranks
  checksum = global sum of (u_interior^2) across all ranks
  IF NOT periodic:
    u_exact = cos(sqrt(3) * pi * (nsteps * dt)) * phi
    max_err = max |u_interior - u_exact| reduced to rank 0

  IF rank == 0:
    print grid size, periodic flag, max times, checksum, and max_err (if non-periodic)
```

## Results
These results are compuated based on the serial case with 1 processor which takes a total time of 28.1249 seconds

| p | Decomposition | Grid Dims | Total Time T(p) (s) | Speedup T(1)/T(p) | Max Compuatation (s) | Max Communication (s) | Computation / Communication Share of T(p) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Serial | 1 × 1 × 1 | 28.1249 | 1.00× | 27.9398 | 0.1830 | 99.3% / 0.7% |
| 8 | Slabs | 8 × 1 × 1 | 4.4487 | 6.32× | 4.2579 | 2.9403 | 95.7% / 66.1% |
| 8 | Pencils | 4 × 2 × 1 | 4.4856 | 6.27× | 4.3194 | 3.0120 | 96.3% / 67.1% |
| 8 | Cubes | 2 × 2 × 2 | 4.6007 | 6.11× | 4.3791 | 3.0494 | 95.2% / 66.3% |
| 64 | Slabs | 64 × 1 × 1 | 1.0379 | 27.10× | 0.6587 | 0.6218 | 63.5% / 59.9% |
| 64 | Pencils | 8 × 8 × 1 | 0.6858 | 41.01× | 0.5213 | 0.2165 | 76.0% / 31.6% |
| 64 | Cubes | 4 × 4 × 4 | 0.7202 | 39.05× | 0.5706 | 0.2151 | 79.2% / 29.9% |
| 512 | Slabs | — | — | — | — | — | — |
| 512 | Pencils | 32 × 16 × 1 | 0.4152 | 67.74x | 0.0712 | 0.3577 | 17.1% / 86.1% |
| 512 | Cubes | 8 × 8 × 8 | 0.1926 | 146.03x | 0.0765 | 0.1273 | 39.7% / 66.1% |

These results do make sense, espeically regarding pencils and cubes being better than slabs. Being able to break up the problem into smaller pieces, even though more communication may occur, allows the problem to solved more locally since less information is being shared when the problem is broken up into smaller chunks. 

Something else that makes sense with this data is that the more processors that are used, the faster it is to solve the wave equation. This makes sense since you are able to solve more sections simolutaniously. Additionally, it does make sense that the time it takes for commuinication and computation decreases as the number of processes increase since, for communication, there is less data that needs to be shared at each data exchange step. This logic also holds for computation as well.
## Analysis
### Proof of the claim that p = 64 is the special core count for a fair three-way comparison.
An important part of this problem is that we want our divisions to be of equal size. 

Lets take the case of slabs. We want a p that can easily divde 128 into equal parts. Since $nx = \frac{N}{p}$ p can be one of the following [1,2,4,8,16,32,64,128]. 

Out of these possible options, we also need to find a combination that works with square pencils. Since $p=m^2$, where `m` is the number of cuts of each axis. The only combination where $p=m^2$ results in a value less than 128 is for p to be equal to [1,4,16,64]

Continuing to look at cubes, we are looking for some value to cut the space into equal sizes across all three axis, $p=m^3$ if we look at the all options, p can only be [1,8,64]

For all three cases, only `1` and `64` are present, meaning that when p is either 1 or 64, all three cases, slabs, pencils, and cubes are of equal sizes. Having this equal size allows us to have a better understanding of which is better, as demonstrated by later parts of this writeup, communication time is based on a variety of different situtaions so it can be difficult to compare if everything else is not even.

### Why are Slabs impossible for p > 128?

Slabs are impossible if we have over 128 processors due to the following:
```python
def split_dimension(N, processors, rank):
    # start_index --------- left_index + base_size 
    #             base_size
    base_size = N // processors
    left_index = rank * base_size
    return left_index, left_index + base_size
```
This function determines how to break up the region between all of the processors. Since `N=128`, if processors was over that, than we would not be able to even break up the space across all processors. Specifically, `base_size = N // processors` becomes 0 when processors > 128, giving every rank an empty slice (0, 0) instead of a non-empty slab.

Outside of code, it is also impossible since `N=128` is indicating into how many sections the region can be cut into. The first 128 processors would be allocated some data but the p-128 processors would be allocated nothing, violating the condition that each processor must have an equal amount of data. 

### Halo Count and communication
The Halo count, H_Q is computed as $H_Q = 2(n_xn_y + n_yn_z + n_xn_z)$ where $n_xn_y$ is the communication across the z faces, $n_zn_y$ is the communication across the x faces, and $n_yn_z$ is the communication across the z faces.

When looking at the cases for slabs, pencils, and cubes are equal sizes we can see the following:

#### Slabs
We only slice along the x axis so there is only communication across the x faces. Therefore we have 

$n_x = \frac{N}{p}$, $n_y = N$, and $n_z = N$

Resulting in $H_Q = 2(n_yn_z) = 2(N^2) = 2N^2$

#### Pencils
Lets assume that the pencils are square. Since in this case, the pencils are cut across the x and y axis, those are the faces where we have communication. Therefore we have 

$n_x = \frac{N}{\sqrt{p}}$, $n_y = \frac{N}{\sqrt{p}}$, and $n_z = N$

Resulting in $H_Q = 2(n_yn_z + n_xn_z) = 2(\frac{N}{\sqrt{p}}N + \frac{N}{\sqrt{p}}N) = \frac{4N^2}{\sqrt{p}}$

#### Cubes
Lets assume that the cubes are of equal size. Since in this case, the cubes are cut across all axis and each face has communication across it. Therefore we have :

$n_x = \frac{N}{p^\frac{1}{3}}$, $n_y = \frac{N}{p^\frac{1}{3}}$, and $n_z = \frac{N}{p^\frac{1}{3}}$

Resulting in $H_Q = 2(n_yn_z + n_xn_z + n_xn_y) = 2(3(\frac{N}{p^\frac{1}{3}}*\frac{N}{p^\frac{1}{3}})) = \frac{6N^2}{p^\frac{2}{3}}$

#### Taking a look at when p = 8 for Pencils and Cubes
For pencils, we are looking at the decomposition of 4x2x1, The x dimension being cut into 4 and the y cut into 2. We can than rewrite the $H_Q$ equation to be

$n_x = \frac{N}{4}$, $n_y = \frac{N}{2}$, and $n_z = N$

$H_Q = 2(n_yn_z + n_xn_z) = 2(\frac{N}{2}N + \frac{N}{4}N) = \frac{3N^2}{2} = 1.5N^2$


For cubes, we are looking at the decomposition of 2x2x2 with all three dimensions being cut into 3 The x dimension being cut into 4 and the y cut into 2. We can than rewrite the $H_Q$ equation to be

$n_x = \frac{N}{2}$, $n_y = \frac{N}{2}$, and $n_z = \frac{N}{2}$

$H_Q = 2(n_yn_z + n_xn_z) = 2(\frac{N}{2}*\frac{N}{2} + \frac{N}{2}* \frac{N}{2}) = \frac{6N^2}{4} = 1.5N^2$

For each of these cases, they both take very similar amount of time. Total time 4.4856/4.6007, 4.3194/4.3791 for computation, and 3.0120/3.0494 for communication for pencil/cubes with cubes only taking slightly longer.

Communication time does not appear to follow only halo size or only message count but instead a combination of both. 

It can't just be halo size beacuse for the case of p = 8 both pencils and cubes have the same halo size of $1.5N^2$ with very similar times. However for the slabs, which have a halo size of $2N^2$, its communication time is shorter with only 2.9403. If it was just halo size, you would expect comunication time to decrease as halo size decreases but this does not seem to be the case

It also can't just be the message count either. Cubes have to run 6 successful `Sendrecv` calls across the 3 communication faces, pencils only need to run 4 successful ones, and slabs only need to use 2. However, if we look at the case where p = 64, we see that even though cubes have many more `Sendrecv` calls, the communication time of cubes is still faster than slabs (0.2151 vs 0.6218). It is important to note however, that this does have some impact and will generally cause cases, where the halo size is equal, situtaions where more `Sendrecv` calls are done to be slower than those who have less of said calls.

Therefore, it must be the case that both message count AND halo size play a role in communication time and care must be taken to find the best combination when deciding to split up problems.

### Periodic timing
| Decomposition | Non-Periodic T(64) | Periodic T(64) | Non-Periodic Communication | Periodic Communication | Change in Communication Timing | 
| --- | --- | --- | --- | --- | --- | 
| Slabs (64x1x1) | 1.0379 | 1.0596 | 0.6218 | 0.6451 | +0.0233 |
| Pencils (8x8x1) | 0.6858 | 0.6952 | 0.2165 | 0.2168 | +0.0003|
| Cubes (4x4x4) | 0.7202 | 0.9234 | 0.2151 | 0.3781 | +0.1630 |


The increase in communication does make sense since without using the periodic way of communication, we can take advantage of `MPI.PROC_NULL`. `MPI.PROC_NULL` is the notation that MPI uses when looking at a coordinate system. For example, we have a row of processors 1 - 2 - 3 in that order. Processor 2 is able to send and recieve data from its neighbors since they both exist however, if processor 3 tries to send data to it's next processor, there is nothing there. `MPI.PROC_NULL` is a negitive value which is the indicator that there is nothing to send data to so the `SendRecv` operation does not try to send any information.

However, when using periodic, `MPI.PROC_NULL` is never negitive as all processors have a next neighbor as it loops, for example 1--> 2 --> 3 --> 1. This means that instead of the no communication that happens when processor 3 tries to send data in the previous example, processor 3 DOES have somewhere to send the data to so `SendRecv` does send data, using some communication time. 

Therefore, this increase in communication time makes sense and follows theory.