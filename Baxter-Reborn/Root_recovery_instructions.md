# USB Recovery Procedure

> **Status (October 2026):** This is an **emergency recovery reference**, not a routine Baxter startup guide. Recent sessions confirmed normal SSH access and ROS operation; use the standard Baxter SSH/ROS guide for day-to-day work. Perform offline recovery only with the robot owner’s authorisation, a verified backup, and physical access.

Use this procedure when Baxter still boots from its internal drive but you cannot obtain the required system access normally, for example when:

* the `root` password is unknown;

* the `hlr` password is unknown;

* `ruser` cannot obtain administrative access;

* Baxter cannot be repaired from its normal Gentoo shell.

This procedure is intended for ****account recovery and inspection of the existing Baxter installation****. It does not reinstall Baxter or replace the RSDK image.

# BIOS Access / BIOS Password Recovery

Baxter may request a BIOS password when attempting to enter the BIOS or boot-device menu.

If the BIOS displays a lockout/challenge code after entering an incorrect password, record the code exactly as displayed.

A BIOS password recovery code may be obtained from:

https\://bios-pw.org/

Enter the displayed BIOS challenge code into the website and use the corresponding recovery password provided.

Once BIOS access is available:

1. Open the boot-device menu or BIOS boot settings.

2. Select the bootable Linux/Ubuntu USB.

3. Boot from the USB.

4. Choose ****Try Ubuntu**** rather than installing Ubuntu.

> ****Important:**** Record the BIOS challenge code before restarting Baxter, as the displayed code may change. This procedure is only for recovering access to the Baxter system you are authorized to administer.

**---**

# 1. Understand the Recovery Environments

During USB recovery, there are three different environments.

## Environment A: Ubuntu Live USB

After booting the USB and choosing ****Try Ubuntu****, commands initially operate on the temporary Ubuntu system running from the USB.

Typical prompt:

```text

ubuntu@ubuntu:\~$

```

Commands using `sudo` in the first few steps are run here.

**---**

## Environment B: Baxter Filesystem Mounted at `/mnt/baxter`

After mounting Baxter's internal partition:

```text

/mnt/baxter

```

represents the root filesystem of the installed Baxter Gentoo system.

For example:

```text

/mnt/baxter/etc/passwd

```

is Baxter's real:

```text

/etc/passwd

```

Do not confuse `/etc` in the Ubuntu Live environment with `/mnt/baxter/etc`.

**---**

## Environment C: Chrooted Baxter Filesystem

After:

```bash

sudo chroot /mnt/baxter /bin/bash

```

the mounted Baxter filesystem becomes `/`.

Commands such as:

```bash

passwd root

```

now modify the installed Baxter system rather than the Ubuntu Live USB.

This is the environment in which password recovery should be performed.

**---**

# 2. Requirements

You need:

* a bootable Ubuntu/Linux USB;

* a keyboard;

* access to Baxter's display;

* access to Baxter's BIOS or boot-device menu.

Do not select an Ubuntu installation option. The USB is only being used as a temporary recovery system.

**---**

# 3. Boot Baxter from the USB

**Run physically on Baxter**

Insert the bootable USB.

Power on Baxter and open the BIOS/boot-device menu.

Select the USB device.

At the Ubuntu menu choose:

```text

Try Ubuntu

```

Do ****not**** choose:

```text

Install Ubuntu

```

Once the live desktop or live terminal appears, open a terminal.

You are now in the ****Ubuntu Live USB environment****.

**---**

# 4. Identify Baxter's Internal Drive

**Run in: Ubuntu Live USB**

First inspect the available block devices:

```bash

lsblk -f

```

You can also use:

```bash

sudo fdisk -l

```

Look for Baxter's internal disk and its Linux filesystem partitions.

Possible device names include:

```text

/dev/sda1

/dev/sda2

/dev/sda3

```

Do not assume that `/dev/sda2` is always correct.

The correct Baxter root partition should contain directories such as:

```text

bin

etc

home

opt

usr

var

```

**---**

# 5. Mount a Candidate Baxter Root Partition

**Run in: Ubuntu Live USB**

Create the mount point:

```bash

sudo mkdir -p /mnt/baxter

```

Mount the candidate partition:

```bash

sudo mount /dev/sdXN /mnt/baxter  # Replace sdXN with the verified root partition

```

Replace:

```text

/dev/sda2

```

with the actual partition identified using `lsblk`.

Inspect it:

```bash

ls -la /mnt/baxter

```

A likely Baxter root filesystem should contain:

```text

bin

etc

home

lib

opt

root

sbin

usr

var

```

Verify specifically that Baxter accounts and RSDK files exist:

```bash

grep -E '^(root|hlr|radmin|ruser):' /mnt/baxter/etc/passwd

```

and:

```bash

ls -la /mnt/baxter/opt/hlr

```

You should see Baxter-specific content such as:

```text

rethink-rsdk

rsdk_external

```

If those are absent, stop and verify that you mounted the correct partition before changing anything. Before modifying credentials or configuration, make a verified backup of important files and record the original state.

**---**

# 6. Mount Required Virtual Filesystems

**Run in: Ubuntu Live USB**

Before entering the Baxter filesystem with `chroot`, mount the runtime system directories:

```bash

sudo mount --bind /dev /mnt/baxter/dev

sudo mount --bind /dev/pts /mnt/baxter/dev/pts

sudo mount -t proc /proc /mnt/baxter/proc

sudo mount -t sysfs /sys /mnt/baxter/sys

```

The `/dev/pts` mount is useful because commands such as `su`, `passwd`, and other interactive programs may otherwise complain that they are not running from a proper terminal.

If `/mnt/baxter/dev/pts` does not exist:

```bash

sudo mkdir -p /mnt/baxter/dev/pts

```

then repeat:

```bash

sudo mount --bind /dev/pts /mnt/baxter/dev/pts

```

**---**

# 7. Enter the Baxter Installation

**Run in: Ubuntu Live USB**

Enter the installed Baxter system:

```bash

sudo chroot /mnt/baxter /bin/bash

```

Check:

```bash

whoami

```

Expected:

```text

root

```

Verify that this is really Baxter:

```bash

cat /etc/passwd | grep -E '^(root|hlr|radmin|ruser):'

```

and:

```bash

ls -la /opt/hlr

```

At this point you are operating on the ****installed Baxter Gentoo filesystem****.

Do not use `sudo` inside the chroot. You are already root.

**---**

# 8. Reset the Root Password

**Run in: Baxter chroot as root**

Use:

```bash

passwd root

```

Enter the new password twice.

A successful password change should end without an error.

Depending on the version of `passwd`, the exact success text may vary.

Do not rely on one particular message such as:

```text

passwd: password updated successfully

```

because Baxter is running an old Gentoo userspace rather than modern Ubuntu.

**---**

# 9. Reset the `hlr` Password

**Run in: Baxter chroot as root**

```bash

passwd hlr

```

Enter the new password twice.

`hlr` is the Rethink runtime account and is separate from both `root` and `ruser`.

**---**

# 10. Reset the `ruser` Password if Needed

**Run in: Baxter chroot as root**

If `ruser` credentials are also unknown:

```bash

passwd ruser

```

This is useful because `ruser` is the normal SSH account used for Baxter SDK commands.

**---**

# 11. Verify the Accounts

**Run in: Baxter chroot as root**

```bash

cat /etc/passwd | grep bash

```

Known accounts include:

```text

root:x:0:0:root:/root:/bin/bash

operator:x:11:0:operator:/root:/bin/bash

hlr:x:9999:9999:added by portage for rethink-rsdk:/home/hlr:/bin/bash

radmin:x:550:550:added by portage for rethink-rsdk:/var/radmin:/bin/bash

ruser:x:551:551:added by portage for rethink-rsdk:/home/ruser:/bin/bash

```

The exact list may include additional users.

Verify the password entries exist:

```bash

grep -E '^(root|hlr|ruser):' /etc/shadow

```

Do not copy or publish the contents of `/etc/shadow`. It contains password hashes.

**---**

# 12. Check Whether Accounts Are Locked

**Run in: Baxter chroot as root**

Inspect account state:

```bash

passwd -S root

passwd -S hlr

passwd -S ruser

```

If a required account is explicitly locked and you intentionally want to unlock it:

```bash

passwd -u root

passwd -u hlr

passwd -u ruser

```

Only unlock accounts you actually need. Do not weaken SSH or privilege settings as part of routine recovery.

**---**

# 13. Administrative Access for `ruser`

Baxter's Gentoo installation does ****not**** use Ubuntu's `sudo` group.

If administrative access through `ruser` is required, first inspect:

```bash

grep '^wheel:' /etc/group

```

and:

```bash

groups ruser

```

If `wheel` exists and you intentionally want `ruser` in it:

```bash

usermod -aG wheel ruser

```

Then inspect the sudo configuration using:

```bash

visudo

```

A typical Gentoo sudoers configuration may contain:

```text

%wheel ALL=(ALL) ALL

```

Do not assume this line exists or is enabled.

Passwordless sudo such as:

```text

ruser ALL=(ALL) NOPASSWD: ALL

```

should only be used as a temporary recovery measure because it gives the SSH account unrestricted root access.

If root login through:

```bash

su -

```

works reliably, permanent passwordless sudo is usually unnecessary.

**---**

# 14. Verify the RSDK `live` Symlink

**Run in: Baxter chroot as root**

Inspect:

```bash

ls -la /opt/hlr

```

A healthy installation should have an RSDK `live` symlink pointing at the active RSDK installation.

For this robot it has been observed as:

```text

live -> /opt/hlr/rethink-rsdk

```

or equivalently:

```text

live -> rethink-rsdk

```

If the link already exists and resolves correctly, ****do not change it****.

Check:

```bash

readlink -f /opt/hlr/live

```

Expected for the current installation:

```text

/opt/hlr/rethink-rsdk

```

Only recreate it if it is genuinely missing or broken:

```bash

ln -sfn /opt/hlr/rethink-rsdk /opt/hlr/live

```

Then verify again:

```bash

readlink -f /opt/hlr/live

```

**---**

# 15. Inspect the Build Type

**Run in: Baxter chroot as root**

Check:

```bash

cat /opt/hlr/live/etc/build-type

```

This robot has previously operated with:

```text

release-rsdk

```

However, ****do not automatically overwrite this file during every USB recovery****.

The correct recovery procedure is:

1. inspect the existing value;

2. record it;

3. leave it unchanged unless there is evidence that it is corrupted.

Only if the value has previously been verified for this specific robot and the file is genuinely wrong should it be changed.

For example:

```bash

echo "release-rsdk" > /opt/hlr/live/etc/build-type

```

should be treated as a repair action, not a routine recovery step.

**---**

# 16. Inspect Baxter's Network Configuration

**Run in: Baxter chroot as root**

Before rebooting, it can be useful to record:

```bash

cat /etc/conf.d/net

```

Do not modify the internal Baxter interfaces during routine password recovery.

In particular, do not guess replacement addresses for `net1`.

The internal network configuration is part of Baxter's hardware/runtime environment and changing it may prevent Rethink services from starting correctly.

**---**

# 17. Optional: Verify RSDK Files Exist

**Run in: Baxter chroot as root**

```bash

ls -la /opt/hlr/rethink-rsdk

ls -la /opt/hlr/rsdk_external

```

Also verify:

```bash

test -f /opt/hlr/live/etc/setup.sh && echo "RSDK setup found"

```

and:

```bash

test -x /opt/hlr/live/bin/rethink-start && echo "RSDK launcher found"

```

Do not reinstall or delete RSDK files merely because the Baxter GUI is not currently working.

**---**

# 18. Exit the Baxter Chroot

**Run in: Baxter chroot**

```bash

exit

```

You should return to the Ubuntu Live USB shell.

Confirm:

```bash

whoami

```

This will normally show the Ubuntu Live user rather than Baxter's root account.

**---**

# 19. Unmount the Baxter Filesystem Cleanly

**Run in: Ubuntu Live USB**

Unmount in reverse order:

```bash

sudo umount /mnt/baxter/dev/pts

sudo umount /mnt/baxter/dev

sudo umount /mnt/baxter/proc

sudo umount /mnt/baxter/sys

sudo umount /mnt/baxter

```

If one reports:

```text

target is busy

```

check that no shell is still inside `/mnt/baxter`:

```bash

pwd

```

Move back to the live user's home directory:

```bash

cd \~

```

Then retry the unmount.

Do not force-unmount unless necessary. Verify all mounts have been released using `findmnt -R /mnt/baxter` before rebooting.

**---**

# 20. Reboot into Baxter Normally

**Run in: Ubuntu Live USB**

```bash

sudo reboot

```

Remove the USB when the machine begins rebooting or when prompted.

Allow Baxter to boot from its internal drive.

**---**

# 21. Verify `ruser` SSH Access

**Run on: Ubuntu host PC**

Configure the host Ethernet connection:

```bash

sudo ip addr flush dev enp56s0

sudo ip addr add 192.168.0.100/24 dev enp56s0

sudo ip link set enp56s0 up

```

Test:

```bash

ping -c 3 192.168.0.10

```

Then:

```bash

ssh ruser@192.168.0.10

```

**---**

# 22. Verify Root Access

**Run on: Baxter as `ruser`**

```bash

su -

```

Enter the password set during USB recovery.

Verify:

```bash

whoami

```

Expected:

```text

root

```

**---**

# 23. Verify `hlr` Access

From a normal non-root Baxter shell, test:

```bash

su - hlr

```

Enter the `hlr` password.

Then:

```bash

whoami

```

Expected:

```text

hlr

```

Exit:

```bash

exit

```

**---**

# 24. Verify Baxter ROS After Recovery

**Run on: Baxter as `ruser`**

```bash

source /opt/ros/indigo/setup.bash

source /home/ruser/ros-ws/devel/setup.bash

```

Check:

```bash

rosnode list

```

Then:

```bash

rostopic echo -n 1 /robot/state

```

Do not start a second `roscore` if Baxter's ROS master is already running.

**---**

# 25. Verify Low-Level Robot Configuration Only When Needed

If there is reason to check the JCB configuration, do not run `robot_config -d` while the `MotorController` is active.

First disable Baxter:

```bash

rosrun baxter_tools enable_robot.py -d

```

Become root:

```bash

su -

```

Stop the Rethink runtime:

```bash

/etc/init.d/rethink stop

```

Verify:

```bash

ps aux | grep MotorController | grep -v grep

```

There should be no active `MotorController`.

Then:

```bash

source /opt/hlr/live/etc/setup.sh

robot_config -d

```

A healthy run should finish with messages similar to:

```text

JCB firmware is OK.

Checking jcb datablock status... OK.

Morphology is OK.

JCB configuration is OK.

Robot data files are up to date.

```

and:

```bash

cat /opt/hlr/rethink-rsdk/log/robot_config.status

```

should report:

```text

[OK]

```

Restart the runtime afterward:

```bash

/etc/init.d/rethink start

```

**---**

# 26. Important Recovery Rules

During USB recovery:

* do not install Ubuntu onto Baxter;

* do not format Baxter's internal disk;

* do not assume a partition number without verifying its contents;

* do not edit the Ubuntu Live USB's `/etc/passwd` by mistake;

* do not delete `/opt/hlr`;

* do not replace the RSDK installation unless a known-good recovery image is available;

* do not change `net1` based on guessed IP addresses;

* do not overwrite `build-type` unless its correct value has been verified;

* do not run firmware-writing options such as `robot_config -w` merely to diagnose a problem;

* prefer account recovery and inspection over reinstalling the system.

**---**

# 27. Short USB Recovery Version

For an ordinary password-recovery session, the essential sequence is:

## Ubuntu Live USB

```bash

lsblk -f

sudo mkdir -p /mnt/baxter

sudo mount /dev/sdaX /mnt/baxter

grep -E '^(root|hlr|ruser):' /mnt/baxter/etc/passwd

ls /mnt/baxter/opt/hlr

sudo mount --bind /dev /mnt/baxter/dev

sudo mkdir -p /mnt/baxter/dev/pts

sudo mount --bind /dev/pts /mnt/baxter/dev/pts

sudo mount -t proc /proc /mnt/baxter/proc

sudo mount -t sysfs /sys /mnt/baxter/sys

sudo chroot /mnt/baxter /bin/bash

```

## Baxter chroot

```bash

passwd root

passwd hlr

passwd ruser

grep -E '^(root|hlr|ruser):' /etc/passwd

readlink -f /opt/hlr/live

cat /opt/hlr/live/etc/build-type

exit

```

## Ubuntu Live USB

```bash

cd \~

sudo umount /mnt/baxter/dev/pts

sudo umount /mnt/baxter/dev

sudo umount /mnt/baxter/proc

sudo umount /mnt/baxter/sys

sudo umount /mnt/baxter

sudo reboot

```

Then remove the USB and boot Baxter normally.