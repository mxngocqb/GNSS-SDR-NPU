#!/bin/bash
# hailort-pcie-driver 4.23.0 on Linux 6.18: hailo_vdma_buffer_map() calls find_vma() without the mmap lock; the
# kernel prints a warning with a stack trace for every mapped buffer (slow). Take the lock around the call.
# Run as root; rebuilds and reloads the module (no reboot).
set -e
D=/usr/src/hailort-pcie-driver/linux/vdma/memory.c
grep -q "mmap_read_lock(current->mm);.*patched" $D || {
  cp -n $D $D.orig
  sed -i 's|^        vma = find_vma(current->mm, addr_or_fd);|        mmap_read_lock(current->mm);   /* patched */\n        vma = find_vma(current->mm, addr_or_fd);\n        mmap_read_unlock(current->mm);|' $D; }
grep -n "find_vma" -B1 -A1 $D
cd /usr/src/hailort-pcie-driver/linux/pcie
systemctl stop hailort
make clean > /dev/null 2>&1; make all > /tmp/hailo_build.log 2>&1 && make install > /tmp/hailo_inst.log 2>&1
modprobe -r hailo_pci && modprobe hailo_pci
systemctl start hailort; sleep 2; lsmod | grep hailo
