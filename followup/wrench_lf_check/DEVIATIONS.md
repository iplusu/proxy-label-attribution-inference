# Deviations

1. **Restart before any result existed.** The first run started at 16:58:27 EST on 2026-12-26 and was stopped at about 17:44 EST, during the last task (SMS), to move the computation to another server. It had printed only "done" lines for three tasks and had written no result file. No value had been seen. There was no error.
2. **Second run.** The same manifest (digest in `APPROVED.txt`) ran from the start on the other server, with the same Python, NumPy, SciPy, and scikit-learn versions and with BLAS limited to 8 threads. It finished with exit code 0 and produced `out/summary.json`. The Python path in section 7 of `PREREG.md` differed on that server.
