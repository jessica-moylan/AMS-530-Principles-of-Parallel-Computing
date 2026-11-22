# Project 4 Question 2:

## Project Description

Goal: How do you calcuate the area of a heart using a variety of different methods:

1. sampling the whole box
2. using p slices, either vertical or horizontal slices
3. using sqrt(p) x sqrt(p) even cells across the entire region

And do these different methods have an impact on reducing the mean error?

## Program Structure

Files included on this project:
- [heart_curve.py](/project4/heart_curve.py): The source code for finding the area within the heart curve

- [output_taskA_horizontal.txt](/project4/output_taskA_horizontal.txt): Mean and standard deviation per each method, using 16 processors with method 2 being done with horizontal slices

- [output_taskA_vertical.txt](/project4/output_taskA_vertical.txt): Mean and standard deviation per each method, using 16 processors with method 2 being done with vertical slices

- [output_taskB_horizontal.txt](/project4/output_taskB_horizontal.txt): Mean and standard deviation per each method, using 36 processors with method 2 being done with horizontal slices

- [output_taskB_vertical.txt](/project4/output_taskB_vertical.txt): Mean and standard deviation per each method, using 36 processors with method 2 being done with vertical slices

- [project4.slurm](/project4/project4.slurm): The bash script submitted to Seawulf (with `sbatch project4.slurm`) that started the program.

## Code Analysis

The Puesdocode:
``` text
FOR each method IN [1, 2, 3]:
    # Partition is static per method and rank
    (sec_xmin, sec_xmax, sec_ymin, sec_ymax) =
        get_rank_subdomains(method, rank, size, x_min, x_max, y_min, y_max, horizontal)
    sub_area = (sec_xmax - sec_xmin) * (sec_ymax - sec_ymin)

    FOR each (point_idx, n) IN enumerate(n_counts, start=1):
        IF rank == 0:
            trial_rel_errors = empty list

        FOR trial = 0 TO num_trials - 1:
            # All ranks sample their assigned subdomain independently using a deterministic seed
            rng = init_rng(seed=[])

            x = uniform(sec_xmin, sec_xmax, count=n, rng=rng)
            y = uniform(sec_ymin, sec_ymax, count=n, rng=rng)

            inside_heart_region_count 

            local_est = sub_area * (inside_heart_region_count / n)

            # Get local estimates from all ranks
            sum_est = MPI_Reduce(sendbuf=local_est, op=MPI_SUM, root=0)

            IF rank == 0:
                IF method == 1:
                    # Average p independent whole-box estimates
                    global_est = sum_est / size
                ELSE:
                    # Sum p disjoint stratified subdomain estimates
                    global_est = sum_est
                END IF

                rel_error = abs(global_est - true_area) / true_area
                append rel_error to trial_rel_errors
            END IF
        END FOR

        MPI_Barrier(comm)

        IF rank == 0:
            mean_rel_error = mean(trial_rel_errors)
            std_rel_error  = std_dev(trial_rel_errors, ddof=1)
        END IF
    END FOR
END FOR
```

## Results

Each experiment was repeated 30 times with seeds distinct to the method and trial. Method 2 was run with both vertical and horizontal slices.

Mean ± standard deviation of the relative error over 30 trials.

| Task | p | n (per core) | Total N | Method 1 | Method 2 (vertical) | Method 2 (horizontal) | Method 3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 16 | 3.6e5 | 5.76e6 | 2.38e-4 ± 1.34e-4 | 1.50e-4 ± 1.05e-4 | 1.57e-4 ± 1.05e-4 | 1.80e-4 ± 1.08e-4 |
| A2 | 16 | 3.6e6 | 5.76e7 | 7.45e-5 ± 6.65e-5 | 6.46e-5 ± 5.95e-5 | 4.29e-5 ± 2.88e-5 | 4.66e-5 ± 3.78e-5 |
| A3 | 16 | 3.6e7 | 5.76e8 | 2.36e-5 ± 1.47e-5 | 1.73e-5 ± 1.53e-5 | 1.69e-5 ± 1.25e-5 | 1.55e-5 ± 1.18e-5 |
| B1 | 36 | 1.6e5 | 5.76e6 | 1.97e-4 ± 1.70e-4 | 1.89e-4 ± 1.01e-4 | 1.55e-4 ± 9.89e-5 | 1.19e-4 ± 9.04e-5 |
| B2 | 36 | 1.6e6 | 5.76e7 | 7.90e-5 ± 5.97e-5 | 5.67e-5 ± 3.34e-5 | 4.20e-5 ± 3.19e-5 | 4.26e-5 ± 3.57e-5 |
| B3 | 36 | 1.6e7 | 5.76e8 | 2.35e-5 ± 1.97e-5 | 2.07e-5 ± 1.59e-5 | 1.47e-5 ± 9.08e-6 | 1.48e-5 ± 1.19e-5 |

![plot](error_vs_samples.png)

Method 1 follows the −1/2 reference line at both p = 16 and p = 36. Method 1 also similar errors for p = 16 and p = 36 at equal N which can be expected since it only depends on the total number of samples.

Methods 2, for both horizontal and vertical, and 3 are also parallel to the reference line but sit lower. We can see that stratification just lowers the constant and decreases the relative error. There does appear to be a slight diviation from parallel for Method 2 (vertical) for 16 processors but that can be attributed to noise.

## Analysis

### Does stratification reduce error?
It does appear that stratification reduces the error compared to Method 1. The table below shows (Mean Error for a specific configuration)/(Method 1 mean of the same task). A value below 1 means that configuration had **LESS** error.

| Task | Method 2 (vertical) | Method 2 (horizontal) | Method 3 |
| --- | --- | --- | --- |
| A1 | 0.63 | 0.66 | 0.76 |
| A2 | 0.87 | 0.58 | 0.63 |
| A3 | 0.73 | 0.72 | 0.66 |
| B1 | 0.96 | 0.79 | 0.61 |
| B2 | 0.72 | 0.53 | 0.54 |
| B3 | 0.88 | 0.62 | 0.63 |

All 18 values are below 1, ranging from 0.53 to 0.96 so we can say that stratification reduced the error by roughly 20% for vertical slices, about 35% for horizontal slices, and 36% for Method 3. 

Something that suprised me was that I expected Method 3 to be signifcantly better than Method 2 since it is sampling over a smaller region, but based on my observations, there doesn't appear to have much improvement. 

However, with only 30 trials, there might be some noise that is making the two peferred methods, horizontal slices and method 3 hard to differentiate. Even though this might be the case, we can still come to the conclusion that dividing up the sample space does result in having a smaller error than sampling them entire region at the same time.

### Vertical vs Horizontal slices
There appears to be a small difference between vertical and horizontal slices, with a slight preference toward horizontal, which I did not expect. Horizontal was lower in A2, B1, B2 and B3, they were tied in A3 (0.73 vs 0.72), and vertical was slightly lower in A1 (0.63 vs 0.66).

However, with only 30 trials, it is difficult to say if this is a real difference or just noise. For 16 processors, the differences are within about one standard error of each other. For 36 processors, horizontal is better in all three tasks (0.79, 0.53, 0.62 vs 0.96, 0.72, 0.88). 

One reason why there might be a difference is since the heart is only vertically symetric. Therefore, the vertical and horizontal slices cut the boundary differently. To get a better idea if there is actually a difference between horizontal and vertical splits, we could perform more trials and with more processors.