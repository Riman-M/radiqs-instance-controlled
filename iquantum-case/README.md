# iQuantum case study

This folder holds the second case study of the paper (Section 3.6 and Supplementary Section S4): the five checks applied to the iQuantum harness of our earlier routing study.

## Contents

- `iQuantumCheckRunner.java`: the check runner. It copies the configuration of the released runner `iQuantumHybridMultiDatasetRunner.java` (task sets, edge and cloud processors, calibration profiles, policy weights, stress transform) and adds the checks. The released runner is not changed.
- `check-iquantum.py`: compares the runner's records and writes `iquantum-analysis/`. It stops on the first failed gate.
- `checks/`: per-task and summary records of every run.
- `iquantum-analysis/`: gates, comparisons and one row per source of variation (`sources.csv`).

## Repeating the runs

The simulator is not copied here. Use the QCFAR code at the commit the runs used:

```
git clone -c core.longpaths=true https://github.com/Riman-M/QCFAR iquantum-work
cd iquantum-work
git checkout e841db73c9fe977644e8c0e9703390953b2c1147
```

Copy `iQuantumCheckRunner.java` to `modules/iquantum-examples/src/main/java/org/iquantum/examples/hybrid/` and `check-iquantum.py` to the folder root. Then, from the folder root (PowerShell):

```
mvn -q -DskipTests install
mvn -q dependency:build-classpath "-Dmdep.outputFile=$PWD\cp.txt" -f modules\iquantum-examples\pom.xml
$cp = "modules\iquantum-examples\target\classes;" + (Get-Content cp.txt)
java -cp $cp org.iquantum.examples.hybrid.iQuantumCheckRunner
python check-iquantum.py
```

With `MODE = "all"` the runner does every step, each in its own Java process: the seven deterministic policies in forward and then reverse order, the same forward pass in a second process, a seeded lottery twice, and the released unseeded lottery five times. `check-iquantum.py` also checks that the forward pass reproduces `iQuantumAggregate-20-08-2026_18-06-10.csv`, the aggregate released with that commit.
