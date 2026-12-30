#!/usr/bin/env bash
# A Slurm cluster of one machine on an Ubuntu 24.04 runner. Run as root after
# `apt-get install slurm-wlm munge`. No accounting and no cgroup limits.
set -euo pipefail

host="$(hostname -s)"
getent hosts "$host" > /dev/null || echo "127.0.0.1 $host" >> /etc/hosts
mkdir -p /etc/slurm /var/spool/slurmctld /var/spool/slurmd /var/log/slurm
chown slurm: /var/spool/slurmctld /var/log/slurm

# KillWait: seconds between SIGTERM and SIGKILL at the time limit.
cat > /etc/slurm/slurm.conf <<CONF
ClusterName=try
SlurmctldHost=${host}
SlurmUser=slurm
AuthType=auth/munge
MpiDefault=none
ProctrackType=proctrack/linuxproc
TaskPlugin=task/none
ReturnToService=2
KillWait=5
GresTypes=gpu
SelectType=select/cons_tres
SelectTypeParameters=CR_CPU
SlurmctldPidFile=/run/slurmctld.pid
SlurmdPidFile=/run/slurmd.pid
StateSaveLocation=/var/spool/slurmctld
SlurmdSpoolDir=/var/spool/slurmd
SlurmctldLogFile=/var/log/slurm/slurmctld.log
SlurmdLogFile=/var/log/slurm/slurmd.log
NodeName=${host} CPUs=$(nproc) RealMemory=4000 State=UNKNOWN
PartitionName=gpu Nodes=${host} Default=YES MaxTime=INFINITE State=UP
CONF
chmod 644 /etc/slurm/slurm.conf

systemctl restart munge
systemctl restart slurmctld
systemctl restart slurmd
for _ in $(seq 60); do
  if [ "$(sinfo -h -o %T)" = idle ]; then
    sinfo
    exit 0
  fi
  sleep 1
done
echo "The node never became idle" >&2
sinfo -R >&2
exit 1
