---
name: monitor-tail-locks-files
description: "On this Windows machine, Monitor watches built on `tail -F` leave orphaned tail.exe processes after expiry, and they lock the files they read (blocked the SURGE safety-monitor log for 11 h)"
metadata:
  node_type: memory
  type: feedback
  originSessionId: a1a6a2f6-f66d-452c-9e4d-b687075c53dd
  modified: 2026-11-05T21:28:26.305Z
---

Monitor commands using Git-Bash `tail -F <file>` keep running as orphaned `tail.exe` processes after the Monitor
expires or is stopped, and they hold the file open without write sharing, so PowerShell `Add-Content` on that file
fails. On 5–6 Nov 2026 this silenced `D:\Research\SURGE\runs\safety.log` from 13:05 to 00:30 (25 orphans).

**Why:** the safety monitor's record is the evidence the user relies on for GPU safety; a silent log is a reporting gap.

**How to apply:** never `tail -F` a log another process appends to (especially `runs/safety.log`); watch with a
polling `grep` loop (open-read-close) instead. After a long session, check for and stop leftover `tail.exe` /
watcher `bash.exe` processes (they are not GPU jobs). Related: [[taskstop-leaves-script-running]] in the GRAFT project.
