# **HPC Configurations**

## **1. Hardware and resource allocation**

### **CPU**
  
| Resource               | Details                         |
| ---------------------- | ------------------------------- |
| CPU model (master)     | AMD EPYC 9354 32-Core Processor |
| Master physical cores  | 64                              |
| Master logical threads | 64                              |
| Master sockets         | 2                               |
| Cores per socket       | 32                              |
| Threads per core       | 1                               |
| Compute node 02 CPUs   | 96                              |
| Compute node 03 CPUs   | 96                              |
| Compute-node CPU model | Not independently verified      |

### **Memory**

| Node            | Total RAM |
| --------------- | --------- |
| Master          | 724 GiB   |
| Compute node 02 | \~770 GB  |
| Compute node 03 | \~768 GB  |

- Per-job RAM: Not confirmed.
- Slurm partition reports `DefMemPerNode=UNLIMITED` and `MaxMemPerNode=UNLIMITED`.
- Actual job memory restrictions may still be imposed through account, QoS or cluster configuration.

### **GPU resources**

| Node            | GPU configuration                   |
| --------------- | ----------------------------------- |
| Master          | 2 × NVIDIA RTX 6000 Ada, 48 GB each |
| Compute node 02 | 2 × NVIDIA A100                     |
| Compute node 03 | 2 × NVIDIA A100                     |

- Total A100 GPUs: 4.
- Total GPUs advertised by Slurm: 6.
- A100 VRAM (40 GB vs 80 GB) is **unverified**; it determines feasible batch sizes and solver backend.
- Master-node student access is restricted; do not assume its GPUs are available for student workloads.
- A100 allocation has not yet been successfully tested.
- **Precision policy:** A100 FP64 is 1:2 of FP32 while RTX 6000 Ada FP64 is only 1:64, so
  production FP64 solves belong on A100 nodes only. The master Ada cards are suitable at most for
  short interactive FP32-only jobs (proxies, dedup fingerprints, geometry QA, STL export); they
  MUST NOT write production stiffness labels. Never silently switch precision or backend on OOM or
  stagnation.

### **Storage**

| Filesystem            | Total  | Available |
| --------------------- | ------ | --------- |
| `/dist_home`          | 331 TB | 258 TB    |
| `/mnt/10tb`           | 10 TB  | 8.5 TB    |
| `/mnt/5tb`            | 5 TB   | 4.9 TB    |
| `/opt`                | 10 TB  | 9.4 TB    |
| `/gfsbricks/disthome` | 111 TB | 88 TB     |

These are shared filesystem capacities, not individual storage quotas.

### **Compute nodes and walltime**

- Student-relevant compute nodes identified: 2.
- Node names:
  - `asaicomputenode02`
  - `asaicomputenode03`
- Maximum partition walltime: **3 days (72 hours)**.

## **2. Job scheduler**

### **Scheduler configuration**

| Parameter              | Value               |
| ---------------------- | ------------------- |
| Scheduler              | Slurm               |
| Version                | 24.11.0             |
| Default partition      | `workq`             |
| Partition availability | `up`                |
| Partition walltime     | 3 days              |
| OverSubscribe          | `NO`                |
| Total nodes advertised | 3, including master |

### **Account and QoS**

| Parameter     | Value      |
| ------------- | ---------- |
| Username      | `abhijith` |
| Slurm account | `cluster`  |
| Assigned QoS  | `normal`   |
| Default QoS   | `normal`   |
| Partition     | `workq`    |

Other QoS policies observed:

- `highprio`
- `singlejob`
- `restricted+`
- `course`

The `course` QoS has a maximum of 8 jobs, 400 submitted jobs and a 5-minute walltime. These limits do not apply automatically to your `normal` QoS.

### **Per-job limits**

| Resource                | Current finding                       |
| ----------------------- | ------------------------------------- |
| Maximum CPUs per node   | Reported unlimited at partition level |
| Maximum memory per node | Reported unlimited at partition level |
| Maximum concurrent jobs | Not confirmed                         |
| Maximum submitted jobs  | Not confirmed                         |
| Maximum GPUs per job    | Not confirmed                         |

### **Job submission parameters**

Typical Slurm parameters:

| Parameter              | Purpose               |
| ---------------------- | --------------------- |
| `-p workq`             | Select partition      |
| `-w asaicomputenode02` | Select compute node   |
| `--gres=gpu:a100:1`    | Request one A100      |
| `--cpus-per-task=4`    | Request four CPUs     |
| `--mem=16G`            | Request 16 GB RAM     |
| `-t 01:00:00`          | Set one-hour walltime |
| `-J experiment`        | Set job name          |
| `-o logs/%j.out`       | Set output file       |
| `-e logs/%j.err`       | Set error file        |

Example interactive allocation:

```
srun -p workq \
     -w asaicomputenode02 \
     --gres=gpu:a100:1 \
     --cpus-per-task=4 \
     --mem=16G \
     -t 00:30:00 \
     --pty bash
```

Example batch submission:

```
#!/bin/bash
#SBATCH --job-name=metamaterials
#SBATCH --partition=workq
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err

module load conda
conda activate metamaterials

python train.py
```

Create the `logs` directory before submitting the job.

## **3. Software environment**

### **Operating system**

| Parameter                            | Value              |
| ------------------------------------ | ------------------ |
| OS                                   | Ubuntu 24.04.4 LTS |
| Architecture                         | x86_64             |
| Kernel (master, previously observed) | 6.8.0-110-generic  |

Compute-node OS and kernel have not been independently verified.

### **Conda and Mamba**

Both are available through environment modules.

| Software | Version | Location                                 |
| -------- | ------- | ---------------------------------------- |
| Conda    | 25.1.1  | `/dist_home/common-apps/conda/bin/conda` |
| Mamba    | 0.11.3  | `/dist_home/common-apps/mamba/bin/mamba` |

Load them using:

```
module load conda
module load mamba
```

Conda environments can be created under your home directory, subject to available quota and installation policy.

### **Available software modules**

| Category             | Available versions                 |
| -------------------- | ---------------------------------- |
| CUDA                 | 11.0, 11.2, 11.8, 12.2, 12.3, 12.5 |
| cuDNN                | 8.0, 8.1, 8.6, 8.7, 8.9, 9.3, 9.8  |
| MATLAB               | R2024b                             |
| Performance tools    | LIKWID                             |
| Environment managers | Conda, Mamba                       |

CUDA 12.5 and cuDNN 9.8 were marked as defaults in the module listing.

### **NVIDIA software**

Previously observed on the master node:

- NVIDIA driver: 580.142.
- Driver-reported CUDA compatibility: 13.0.
- `nvcc` compiler version: 12.4.131.

These values must not be assumed to represent the A100 compute nodes.

### **Internet and user-installed environments**

| Capability                        | Status                                                                         |
| --------------------------------- | ------------------------------------------------------------------------------ |
| Login-node internet               | Not explicitly tested                                                          |
| Compute-node internet             | Not tested                                                                     |
| Conda environment creation        | Basic home-directory write permission confirmed                                |
| User-installed Python packages    | Not explicitly confirmed by policy                                             |
| User-installed CUDA/PyTorch stack | Expected to be managed through Conda, but compute compatibility must be tested |

## **4. Filesystem**

### **Home and project directories**

| Parameter                  | Value                 |
| -------------------------- | --------------------- |
| Home directory             | `/dist_home/abhijith` |
| Filesystem                 | GlusterFS             |
| Mount                      | `/dist_home`          |
| Filesystem capacity        | 331 TB                |
| Available capacity         | 258 TB                |
| Home directory permissions | `drwx------`          |
| Home write access          | Confirmed             |

Recommended project organization:

```
/dist_home/abhijith/
├── projects/
│   └── metamaterials/
├── environments/
│   └── metamaterials/
├── datasets/
├── checkpoints/
├── outputs/
└── logs/
```

This is a proposed directory structure, not a verified existing structure.

### **Scratch directory**

- Official scratch path: Not identified.
- `/scratch`, `/mnt/scratch`, `/work`: Not verified as available.
- `/tmp` exists as a standard Linux temporary directory, but its capacity and cleanup policy are unknown.

### **Storage quotas and cleanup**

| Parameter                 | Status                        |
| ------------------------- | ----------------------------- |
| Personal home quota       | Unknown                       |
| Project quota             | Unknown                       |
| Scratch quota             | Unknown                       |
| Automatic scratch cleanup | Unknown                       |
| Scratch retention period  | Unknown                       |
| Quota utilities           | `quota` and `lfs` unavailable |

Will Contact the HPC administrator for personal quota limits and scratch retention rules.


## **5. Remaining unknowns**

Needs verification

1. Actual per-user CPU, RAM and GPU limits.
2. Maximum concurrent and submitted jobs under `normal`.
3. Successful A100 allocation.
4. A100 driver and CUDA compatibility.
5. Compute-node internet access.
6. Conda package installation policy.
7. Individual `/dist_home` storage quota.
8. Official scratch path and cleanup policy.
9. Whether the master node is available for any student Slurm operations.

Before scheduling production, confirm the remaining hardware items on the allocated node:

```bash
sinfo -o "%P %a %l %D %t %C %G"
scontrol show partition workq
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv
df -h "$HOME"; df -h /tmp
echo "SCRATCH=$SCRATCH WORK=$WORK TMPDIR=$TMPDIR"
nproc; free -g
lscpu | grep -E "Model name|Socket|Core|Thread"
```

Record the A100 variant, CUDA driver/toolkit, PyTorch/CUDA build, NumPy/SciPy/BLAS/FFT versions,
Slurm array/GRES syntax, node-local scratch, and allocation policy in the run's environment lock
before launching a qualified campaign.