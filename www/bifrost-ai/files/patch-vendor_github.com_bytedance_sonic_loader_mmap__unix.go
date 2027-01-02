--- vendor/github.com/bytedance/sonic/loader/mmap_unix.go.orig	2026-12-27 11:18:09 UTC
+++ vendor/github.com/bytedance/sonic/loader/mmap_unix.go
@@ -31,7 +31,7 @@ func mmap(nb int) uintptr {
 
 
 func mmap(nb int) uintptr {
-    if m, _, e := syscall.RawSyscall6(syscall.SYS_MMAP, 0, uintptr(nb), _RW, _AP, 0, 0); e != 0 {
+	if m, _, e := syscall.RawSyscall6(syscall.SYS_MMAP, 0, uintptr(nb), _RW, _AP, ^uintptr(0), 0); e != 0 {
         panic(e)
     } else {
         return m
@@ -42,4 +42,4 @@ func mprotect(p uintptr, nb int) {
     if _, _, err := syscall.RawSyscall(syscall.SYS_MPROTECT, p, uintptr(nb), _RX); err != 0 {
         panic(err)
     }
-}
+}
\ No newline at end of file
