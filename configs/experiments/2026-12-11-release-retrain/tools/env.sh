# Sourced by node-train.sh on every node. Frozen into <run>/job/ when a run first starts.
# venv: torch 2.14.1+cu132 (NCCL 2.30.7), built 12-11 from env-pins-from-old-venv.txt; see LOG.md.
export FME_VENV=/pscratch/sd/m/mahf708/final-hist-v2026.10.0-ace-repo/.venv
export PATH=$FME_VENV/bin:$PATH
export PYTHONPATH=${ACE_SRC:?set ACE_SRC to the run\'s frozen code}${PYTHONPATH:+:$PYTHONPATH}
export PYTHONWARNINGS=ignore::SyntaxWarning
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export HDF5_USE_FILE_LOCKING=FALSE

# NERSC's aws-ofi-nccl net plugin (built for CUDA 13) under torch's own NCCL; the variables are the ones
# module nccl/2.29.2-cu13 sets. Without the plugin, inter-node NCCL falls back to TCP sockets.
OFI=/global/common/software/nersc9/nccl/2.29.2-cu13/plugin/lib
export LD_LIBRARY_PATH=$OFI${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export NCCL_NET="AWS Libfabric" NCCL_SOCKET_IFNAME=hsn NCCL_CROSS_NIC=2 NCCL_NET_GDR_LEVEL=PHB
export FI_CXI_DISABLE_HOST_REGISTER=1 FI_CXI_RDZV_THRESHOLD=0
