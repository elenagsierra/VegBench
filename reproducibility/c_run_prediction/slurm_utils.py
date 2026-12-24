"""Slurm step settings that are safe when submitting from an allocation."""


def step_parameters(*, gpu: bool) -> dict:
    """Use the new job's allocation, not inherited interactive GPU options."""
    return {
        "slurm_setup": [
            "unset SLURM_GPUS SLURM_GPUS_PER_NODE SLURM_GPUS_PER_TASK "
            "SLURM_GPUS_PER_SOCKET SLURM_CPUS_PER_GPU SLURM_MEM_PER_GPU "
            "SLURM_GPU_BIND SLURM_GPU_FREQ SLURM_GRES SLURM_STEP_GRES "
            "SLURM_TRES_PER_TASK SLURM_TRES_BIND SLURM_TRES_FREQ"
        ],
        # GPU steps inherit the GPUs allocated to their new batch job.
        "slurm_srun_args": ["--cpu-bind=none"] + ([] if gpu else ["--gres=none"]),
    }


class ResumableCommand:
    """Requeue the command; trainers recover durable progress from their output."""

    def __init__(self, command, cwd):
        self.command = command
        self.cwd = cwd

    def __call__(self):
        from submitit.helpers import CommandFunction
        return CommandFunction(self.command, cwd=self.cwd)()

    def checkpoint(self):
        from submitit.helpers import DelayedSubmission
        return DelayedSubmission(self)
