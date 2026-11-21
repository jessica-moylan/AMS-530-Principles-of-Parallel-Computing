from mpi4py import MPI
import numpy as np
import math
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--horizontal", action="store_true", help="Use horizontal split for Method 2")

args = parser.parse_args()

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
if size == 16:
    base = 3.6
elif size == 36:
    base = 1.6
else:
    raise ValueError("size must be 16, 36")

def is_inside_heart(x, y):
    return ((x**2 + y**2 - 1)**3 - (x**2) * (y**3)) <= 0.0

def get_rank_subdomain(method, rank, size, x_min, x_max, y_min, y_max, horizontal=False):
    if method == 1:
        return x_min, x_max, y_min, y_max

    elif method == 2:
        if horizontal:
            y_splits = np.linspace(y_min, y_max, size + 1)
            return x_min, x_max, y_splits[rank], y_splits[rank + 1]
        else:
            x_splits = np.linspace(x_min, x_max, size + 1)
            return x_splits[rank], x_splits[rank + 1], y_min, y_max
        
    elif method == 3:
        grid_dim = math.isqrt(size)

        row = rank // grid_dim
        col = rank % grid_dim
        
        x_splits = np.linspace(x_min, x_max, grid_dim + 1)
        y_splits = np.linspace(y_min, y_max, grid_dim + 1)
        
        return x_splits[col], x_splits[col + 1], y_splits[row], y_splits[row + 1]

def main():
    x_min, x_max = -1.13903, 1.13903
    y_min, y_max = -1.0, 1.23666
    true_area = 3.66197
    num_trials = 30

    n_counts = [int(round(base * 10**exp)) for exp in [5, 6, 7]]

    all_task_means = {}
    all_task_std = {}

    for method in [1, 2, 3]:
        sec_xmin, sec_xmax, sec_ymin, sec_ymax = get_rank_subdomain(
            method, rank, size, x_min, x_max, y_min, y_max, horizontal=args.horizontal
        )
        sub_area = (sec_xmax - sec_xmin) * (sec_ymax - sec_ymin)

        for point_idx, n in enumerate(n_counts, start=1):
            local_task_errors = []
            
            for trial in range(num_trials):
                rng = np.random.default_rng([2024, method, point_idx, trial, rank])

                x = rng.uniform(sec_xmin, sec_xmax, n)
                y = rng.uniform(sec_ymin, sec_ymax, n)
                inside_count = np.count_nonzero(is_inside_heart(x, y))

                # Local area estimate contribution
                local_mean_estimate = sub_area * (inside_count / n)

                trial_sum_of_mean_estimates = comm.reduce(local_mean_estimate, op=MPI.SUM, root=0)

                if rank == 0:
                    if method == 1:
                        #  Average of p independent whole-box estimates
                        global_est = trial_sum_of_mean_estimates / size
                    else:
                        # Sum of disjoint partition estimates
                        global_est = trial_sum_of_mean_estimates

                    rel_error = abs(global_est - true_area) / true_area
                    local_task_errors.append(rel_error)

            comm.Barrier()
            if rank == 0:
                mean_rel_error = np.mean(local_task_errors)
                std_rel_error = np.std(local_task_errors, ddof=1)

                if method == 2 and args.horizontal:
                    key = f"method_{method}_point_{point_idx}_horizontal"
                elif method == 2 and not args.horizontal:
                    key = f"method_{method}_point_{point_idx}_vertical"
                else:
                    key = f"method_{method}_point_{point_idx}"

                all_task_means[key] = mean_rel_error
                all_task_std[key] = std_rel_error

                print(f"--- Method {method} | Point Config {point_idx} (p={size}, n={n:,}) ---")
                print(f"  Mean Relative Error (30 trials): {mean_rel_error:.6e}")
                print(f"  Std Dev of Relative Error:       {std_rel_error:.6e}\n")

    if rank == 0:
        print("================ Summary Results ================")
        print("Task Relative Error Means Vector:   ", all_task_means)
        print("Task Relative Error Std Dev Vector: ", all_task_std)

if __name__ == "__main__":
    main()
