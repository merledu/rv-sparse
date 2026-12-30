# Read-only platform inventory

From the checkout or source archive root (Python 3.9+):

```sh
python3 tools/platform_info.py --output build/platform-info-01
cat build/platform-info-01/platform.txt
```

Return `platform.txt` and `platform.json`. Choose a new output name each time;
existing evidence is never overwritten. Missing utilities and files are recorded
without failing the entire inventory. Commands have ten-second timeouts, and
proc/sysfs reads are bounded. No packages, governors, CPU affinity or OS vector
policy are changed. No vector instruction is executed for detection.

The inventory records kernel/architecture, logical CPUs and allowed affinity,
compiler/build tools, proc CPU/memory data, CPU0 cache sharing and cpufreq policy
observations. Per-hart ISA strings are preserved, including their common and
varying named extensions. Advertised V does not establish OS availability;
VLEN remains unknown until separately measured. Firmware/lscpu topology can be
inconsistent, so it never silently determines a physical-core scaling grid.

Only a small allowlist of threading/sanitizer variables is captured, rather
than a whole environment dump. The hostname is not collected as a separate
field. Normal tool output and filesystem/build paths can still identify a
machine; review artifacts before public publication.

Git and exported-source revisions are distinguished. A valid `SOURCE_REVISION`
from a source archive wins over an unrelated enclosing checkout. A SHA256
fingerprint covers available C/header/include/Python/JSON inputs under
src/include/tools/bench/tests/platforms, plus Make/CMake and the kernel catalog,
with normalized CRLF and case-sensitive POSIX relative-path ordering on every
host. It is an observation of actual contents, not proof that
an extracted archive remained unedited. The inventory is also captured by the
[profile runner](platform_benchmarks.md).
