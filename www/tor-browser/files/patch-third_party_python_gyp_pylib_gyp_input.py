--- third_party/python/gyp/pylib/gyp/input.py	2026-11-18 16:06:18.000000000 -0600
+++ third_party/python/gyp/pylib/gyp/input.py	2026-11-25 20:51:25.369900000 -0600
@@ -920,7 +920,7 @@
 
           p_stdout, p_stderr = p.communicate('')
 
-          if p.wait() != 0 or p_stderr:
+          if p.wait() != 0:
             p_stderr_decoded = p_stderr.decode('utf-8')
             sys.stderr.write(p_stderr_decoded)
             # Simulate check_call behavior, since check_call only exists
