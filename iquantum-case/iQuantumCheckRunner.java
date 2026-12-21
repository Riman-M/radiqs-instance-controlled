package org.iquantum.examples.hybrid;

import org.iquantum.backends.quantum.IBMQNode;
import org.iquantum.backends.quantum.QNode;
import org.iquantum.brokers.*;
import org.iquantum.core.SimEvent;
import org.iquantum.core.iQuantum;
import org.iquantum.core.iQuantumTags;
import org.iquantum.datacenters.QCloudDatacenter;
import org.iquantum.datacenters.QDatacenterCharacteristics;
import org.iquantum.datacenters.QEdgeDatacenter;
import org.iquantum.gateways.CloudGateway;
import org.iquantum.gateways.EdgeGateway;
import org.iquantum.lists.QNodeList;
import org.iquantum.policies.qtasks.QTaskSchedulerSpaceShared;
import org.iquantum.tasks.QTask;
import org.iquantum.utils.Log;
import org.iquantum.utils.QTaskImporter;

import java.io.BufferedWriter;
import java.io.File;
import java.io.FileOutputStream;
import java.io.FileWriter;
import java.io.IOException;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.security.MessageDigest;
import java.util.*;

/**
 * Checks for the iQuantum harness used by iQuantumHybridMultiDatasetRunner.
 *
 * The configuration (datasets, cloud and edge nodes, calibration profiles,
 * policy weights, stress transform) is copied from that runner without
 * change, so the experiments here are the same experiments. That runner is
 * not modified.
 *
 * With MODE = "all" (the default) one run does every check below, each in
 * its own Java process, writing to the checks/ folders named below. A step
 * whose folder already holds a complete result is skipped; a folder that
 * exists but is incomplete stops the run with an error.
 *
 * A single step can still be run alone by setting MODE and OUT_DIR below.
 * Each step writes into a new folder and refuses to overwrite one that
 * exists.
 *
 *   MODE = "order", OUT_DIR = "checks/order"
 *       The seven deterministic policies, forward order and then reverse
 *       order, in one JVM. Tests whether one experiment leaves state that
 *       changes the next.
 *
 *   MODE = "single", OUT_DIR = "checks/single"
 *       The seven deterministic policies, forward order, once. Run in its
 *       own JVM and compared with order/forward to test whether results
 *       depend on the process.
 *
 *   MODE = "lottery-seeded", OUT_DIR = "checks/lottery-seeded-a", then
 *   again with OUT_DIR = "checks/lottery-seeded-b"
 *       Lottery with a seeded stream, seeds 0 to 4. Run twice, in two
 *       separate JVMs, to show that a seed fixes the result.
 *
 *   MODE = "lottery-unseeded", OUT_DIR = "checks/lottery-unseeded"
 *       The released Lottery (unseeded), five runs.
 *
 * Every experiment writes one per-task CSV, and every pass writes
 * summary.csv with one row per experiment, including a SHA-256 fingerprint
 * of the submitted task list. Any exception stops the run with a non-zero
 * exit code; nothing is skipped.
 */
public class iQuantumCheckRunner {

    // -------------------------------------------------
    // Flags: set these two before each run
    // -------------------------------------------------

    /** all, order, single, lottery-seeded or lottery-unseeded */
    private static final String MODE = "all";

    /** Output folder for a single step; not used when MODE is "all". */
    private static final String OUT_DIR = "checks/order";

    /** The steps of MODE "all": mode, folder, and the passes a complete folder holds. */
    private static final String[][] ALL_STEPS = {
            {"order",            "checks/order",            "forward,reverse"},
            {"single",           "checks/single",           "forward"},
            {"lottery-seeded",   "checks/lottery-seeded-a", "seed-0,seed-1,seed-2,seed-3,seed-4"},
            {"lottery-seeded",   "checks/lottery-seeded-b", "seed-0,seed-1,seed-2,seed-3,seed-4"},
            {"lottery-unseeded", "checks/lottery-unseeded", "run-1,run-2,run-3,run-4,run-5"},
    };

    // -------------------------------------------------
    // Configuration copied from iQuantumHybridMultiDatasetRunner
    // -------------------------------------------------

    private static final String DATASET_DIR = "dataset/iquantum/";

    private static final List<String> DATASETS = Arrays.asList(
            "MQT-Set01-298-10-27-IBMQ27-Opt3-Extra.csv",
            "MQT-Set02-10-27-Mapped-AllAlgorithmLeft-Extra.csv",
            "MQT-Set03-7-127-AllOpt-IBMMapped-Only127-Extra.csv",
            "MQT-Set04-7-127-AllOpt-IBMMapped-Extra.csv"
    );

    /** The released runner's list without Lottery, in the same order. */
    private static final List<String> DETERMINISTIC = Arrays.asList(
            "FCFS", "LoadAware", "QCLAR", "QCLAAR", "QCFAR", "QCFAR20", "QCFARF"
    );

    private static final double QCFAR_ALPHA  = 0.40;
    private static final double QCFAR_BETA   = 0.30;
    private static final double QCFAR_GAMMA  = 0.15;
    private static final double QCFAR_LAMBDA_DEFAULT = 0.15;
    private static final double QCFAR_LAMBDA_TUNED   = 0.20;
    private static final double QCFAR_MU = 0.15;

    private static final boolean[] SCENARIOS = { false, true };

    private static final int[] CLOUD_NODE_IDS = {21, 22, 23, 24, 25, 26};
    private static final int[] CLOUD_CLOPS    = {220, 320, 450, 700, 1000, 1400};
    private static final int[] CLOUD_QV       = {32, 48, 64, 96, 128, 192};

    private static final String[] CLOUD_BACKENDS_HETEROGENEOUS = {
            "ibm_washington", "ibm_sherbrooke", "ibm_washington",
            "ibm_sherbrooke", "ibm_sherbrooke", "ibm_washington"
    };

    private static final int[] EDGE_NODE_IDS = {11, 12, 13, 14, 15};
    private static final String[] EDGE_BACKENDS = {
            "ibm_hanoi", "ibm_auckland", "ibm_cairo", "ibmq_mumbai", "ibmq_kolkata"
    };

    // -------------------------------------------------
    // Check settings
    // -------------------------------------------------

    private static final int[] LOTTERY_SEEDS = {0, 1, 2, 3, 4};
    private static final int LOTTERY_UNSEEDED_RUNS = 5;

    private static PrintStream consoleOut = System.out;

    // -------------------------------------------------
    // Main
    // -------------------------------------------------

    public static void main(String[] args) throws Exception {
        // A child process started by MODE "all" receives its step this way.
        String mode = System.getProperty("check.mode", MODE);
        File outDir = new File(System.getProperty("check.out", OUT_DIR));
        if (mode.equals("all")) {
            runAll();
            return;
        }
        if (outDir.exists()) {
            throw new IllegalStateException("Output folder already exists, refusing to overwrite: "
                    + outDir.getAbsolutePath());
        }
        if (!outDir.mkdirs()) {
            throw new IOException("Cannot create " + outDir.getAbsolutePath());
        }

        // Simulator output goes to a log file; progress goes to the console.
        PrintStream logOut = new PrintStream(new FileOutputStream(new File(outDir, mode + ".log")));
        System.setOut(logOut);
        Log.disable();

        long start = System.currentTimeMillis();
        consoleOut.println("mode=" + mode + " out=" + outDir.getAbsolutePath());

        if (mode.equals("order")) {
            runPass(outDir, "forward", DETERMINISTIC, -1);
            List<String> reversed = new ArrayList<String>(DETERMINISTIC);
            Collections.reverse(reversed);
            runPass(outDir, "reverse", reversed, -1);
        } else if (mode.equals("single")) {
            runPass(outDir, "forward", DETERMINISTIC, -1);
        } else if (mode.equals("lottery-seeded")) {
            for (int seed : LOTTERY_SEEDS) {
                runPass(outDir, "seed-" + seed, Collections.singletonList("LotterySeeded"), seed);
            }
        } else if (mode.equals("lottery-unseeded")) {
            for (int r = 1; r <= LOTTERY_UNSEEDED_RUNS; r++) {
                runPass(outDir, "run-" + r, Collections.singletonList("Lottery"), -1);
            }
        } else {
            throw new IllegalArgumentException("Unknown mode: " + mode);
        }

        logOut.flush();
        logOut.close();
        consoleOut.println("finished in " + (System.currentTimeMillis() - start) / 1000 + " s");
    }

    // -------------------------------------------------
    // MODE "all": each step in its own Java process
    // -------------------------------------------------

    private static void runAll() throws Exception {
        String java = Paths.get(System.getProperty("java.home"), "bin", "java").toString();
        String classPath = System.getProperty("java.class.path");
        long start = System.currentTimeMillis();
        for (String[] step : ALL_STEPS) {
            String mode = step[0];
            File dir = new File(step[1]);
            String[] passes = step[2].split(",");
            int rowsPerPass = mode.startsWith("lottery") ? SCENARIOS.length * DATASETS.size()
                    : SCENARIOS.length * DATASETS.size() * DETERMINISTIC.size();
            if (dir.exists()) {
                checkComplete(dir, passes, rowsPerPass);
                consoleOut.println("skip " + mode + " -> " + step[1] + " (complete result already there)");
                continue;
            }
            consoleOut.println("start " + mode + " -> " + step[1]);
            Process p = new ProcessBuilder(java, "-cp", classPath,
                    "-Dcheck.mode=" + mode, "-Dcheck.out=" + step[1],
                    iQuantumCheckRunner.class.getName())
                    .inheritIO().start();
            int code = p.waitFor();
            if (code != 0) {
                throw new IllegalStateException("Step " + mode + " -> " + step[1]
                        + " failed with exit code " + code);
            }
            checkComplete(dir, passes, rowsPerPass);
        }
        consoleOut.println("all steps finished in " + (System.currentTimeMillis() - start) / 1000
                + " s; now run: python check-iquantum.py");
    }

    /** Fails unless every pass folder holds summary.csv with the expected number of rows. */
    private static void checkComplete(File dir, String[] passes, int rowsPerPass) throws IOException {
        for (String pass : passes) {
            File summary = new File(new File(dir, pass), "summary.csv");
            if (!summary.isFile()) {
                throw new IllegalStateException("Incomplete result, missing " + summary.getAbsolutePath()
                        + "; delete " + dir.getAbsolutePath() + " and run again");
            }
            int rows = java.nio.file.Files.readAllLines(summary.toPath()).size() - 1;
            if (rows != rowsPerPass) {
                throw new IllegalStateException("Incomplete result, " + summary.getAbsolutePath() + " has "
                        + rows + " rows, expected " + rowsPerPass + "; delete " + dir.getAbsolutePath()
                        + " and run again");
            }
        }
    }

    // -------------------------------------------------
    // One pass: every scenario, dataset and listed policy once
    // -------------------------------------------------

    private static void runPass(File outDir, String passName, List<String> policies, int seed)
            throws Exception {
        File passDir = new File(outDir, passName);
        if (!passDir.mkdirs()) {
            throw new IOException("Cannot create " + passDir.getAbsolutePath());
        }
        File summary = new File(passDir, "summary.csv");
        try (BufferedWriter w = new BufferedWriter(new FileWriter(summary))) {
            w.write("pass,position,scenario,dataset,policy,seed,total_submitted,total_completed,"
                    + "edge_completed,cloud_completed,instance_hash,makespan,avg_waiting_time,"
                    + "avg_turnaround_time,avg_cost");
            w.newLine();
        }

        int position = 0;
        for (int s = 0; s < SCENARIOS.length; s++) {
            boolean applyStress = SCENARIOS[s];
            String scenarioTag = applyStress ? "stress" : "no_stress";
            for (int d = 0; d < DATASETS.size(); d++) {
                for (String policy : policies) {
                    position++;
                    long expSeed = experimentSeed(seed, s, d);
                    runOne(passDir, summary, passName, position, scenarioTag, applyStress,
                            DATASETS.get(d), policy, seed, expSeed);
                }
            }
        }
    }

    /**
     * One stream per (seed, scenario, dataset), so a seeded Lottery
     * experiment draws the same numbers whatever ran before it.
     */
    private static long experimentSeed(int seed, int scenarioIdx, int datasetIdx) {
        return 22L * 1000000L + seed * 1000L + scenarioIdx * 100L + datasetIdx;
    }

    private static void runOne(File passDir, File summary, String passName, int position,
                               String scenarioTag, boolean applyStress, String datasetFile,
                               String policy, int seed, long expSeed) throws Exception {

        long t0 = System.currentTimeMillis();
        iQuantum.init(1, Calendar.getInstance(), true);

        QCloudDatacenter qcDatacenter = createQCDatacenter("QCloudDatacenter_" + policy);
        QEdgeDatacenter qeDatacenter = createQEDatacenter("QEdgeDatacenter_" + policy);

        CCloudBroker ccBroker = new CCloudBroker("CCBroker_" + policy);
        CEdgeBroker ceBroker = new CEdgeBroker("CEBroker_" + policy);

        QCloudBroker qcBroker = createQuantumCloudBroker(policy, expSeed);
        QEdgeBroker qeBroker = createQuantumEdgeBroker(policy, expSeed);

        CloudGateway cloudGateway = new CloudGateway("CloudGateway_" + policy, ccBroker, qcBroker);
        EdgeGateway edgeGateway = new EdgeGateway("EdgeGateway_" + policy, ceBroker, qeBroker, cloudGateway);

        List<QTask> submitted = createQTaskList(datasetFile, qeBroker, applyStress);
        String instanceHash = fingerprint(submitted);

        edgeGateway.submitQTasks(submitted);
        iQuantum.startSimulation();
        iQuantum.stopSimulation();

        List<QTask> cloud = qcBroker.getQTaskReceivedList();
        List<QTask> edge = qeBroker.getQTaskReceivedList();

        String setTag = shortDatasetName(datasetFile);
        File taskFile = new File(passDir, scenarioTag + "-" + setTag + "-" + policy + ".csv");
        writeTasks(taskFile, edge, cloud);

        List<QTask> all = new ArrayList<QTask>(edge);
        all.addAll(cloud);
        double sumWait = 0.0, sumTurn = 0.0, sumCost = 0.0;
        double minSub = Double.MAX_VALUE, maxFin = -Double.MAX_VALUE;
        for (QTask q : all) {
            sumWait += q.getWaitingTime();
            sumTurn += q.getFinishTime() - q.getSubmissionTime();
            sumCost += q.getCost();
            minSub = Math.min(minSub, q.getSubmissionTime());
            maxFin = Math.max(maxFin, q.getFinishTime());
        }
        int n = all.size();
        if (n == 0) {
            throw new IllegalStateException("No task completed: " + scenarioTag + " " + setTag + " " + policy);
        }

        try (BufferedWriter w = new BufferedWriter(new FileWriter(summary, true))) {
            w.write(passName + "," + position + "," + scenarioTag + "," + setTag + "," + policy + ","
                    + seed + "," + submitted.size() + "," + n + "," + edge.size() + "," + cloud.size() + ","
                    + instanceHash + "," + (maxFin - minSub) + "," + (sumWait / n) + ","
                    + (sumTurn / n) + "," + (sumCost / n));
            w.newLine();
        }

        consoleOut.println(passName + " #" + position + " " + scenarioTag + " " + setTag + " " + policy
                + " completed=" + n + "/" + submitted.size()
                + " (" + (System.currentTimeMillis() - t0) + " ms)");
    }

    // -------------------------------------------------
    // Outputs
    // -------------------------------------------------

    private static void writeTasks(File f, List<QTask> edge, List<QTask> cloud) throws IOException {
        try (BufferedWriter w = new BufferedWriter(new FileWriter(f))) {
            w.write("qtask_id,layer,qnode_id,submission_time,exec_start_time,finish_time,"
                    + "waiting_time,qpu_time,cost");
            w.newLine();
            writeLayer(w, "edge", edge);
            writeLayer(w, "cloud", cloud);
        }
    }

    private static void writeLayer(BufferedWriter w, String layer, List<QTask> tasks) throws IOException {
        List<QTask> sorted = new ArrayList<QTask>(tasks);
        Collections.sort(sorted, new Comparator<QTask>() {
            @Override
            public int compare(QTask a, QTask b) {
                return Integer.compare(a.getQTaskId(), b.getQTaskId());
            }
        });
        for (QTask q : sorted) {
            w.write(q.getQTaskId() + "," + layer + "," + q.getQNodeId() + ","
                    + q.getSubmissionTime() + "," + q.getExecStartTime() + "," + q.getFinishTime() + ","
                    + q.getWaitingTime() + "," + q.getActualQPUTime() + "," + q.getCost());
            w.newLine();
        }
    }

    /** SHA-256 of the submitted tasks: id, qubits, layers, shots and gate set, in list order. */
    private static String fingerprint(List<QTask> tasks) throws Exception {
        MessageDigest md = MessageDigest.getInstance("SHA-256");
        for (QTask q : tasks) {
            String line = q.getQTaskId() + "," + q.getNumQubits() + "," + q.getNumLayers() + ","
                    + q.getNumShots() + "," + String.join("|", q.getGateSet()) + "\n";
            md.update(line.getBytes(StandardCharsets.UTF_8));
        }
        StringBuilder sb = new StringBuilder();
        for (byte b : md.digest()) {
            sb.append(String.format("%02x", b));
        }
        return sb.substring(0, 16);
    }

    // -------------------------------------------------
    // Brokers (as in the released runner, plus seeded Lottery)
    // -------------------------------------------------

    private static QCloudBroker createQuantumCloudBroker(String policy, long expSeed) throws Exception {
        switch (policy) {
            case "Lottery":
                return new QCloudBroker("QCloudBrokerLottery");
            case "LotterySeeded":
                return new QCloudBrokerLotterySeeded("QCloudBrokerLotterySeeded", new Random(2 * expSeed + 1));
            case "FCFS":
                return new QCloudBrokerFCFS("QCloudBrokerFCFS");
            case "LoadAware":
                return new QCloudBrokerLoadAware("QCloudBrokerLoadAware");
            case "QCLAR":
                return new QCloudBrokerQCLAR("QCloudBrokerQCLAR");
            case "QCLAAR":
                return new QCloudBrokerQCLAAR("QCloudBrokerQCLAAR");
            case "QCFAR":
                return new QCloudBrokerQCFAR("QCloudBrokerQCFAR",
                        QCFAR_ALPHA, QCFAR_BETA, QCFAR_GAMMA, QCFAR_LAMBDA_DEFAULT);
            case "QCFAR20":
                return new QCloudBrokerQCFAR("QCloudBrokerQCFAR20",
                        QCFAR_ALPHA, QCFAR_BETA, QCFAR_GAMMA, QCFAR_LAMBDA_TUNED);
            case "QCFARF":
                return new QCloudBrokerQCFARF("QCloudBrokerQCFARF",
                        QCFAR_ALPHA, QCFAR_BETA, QCFAR_GAMMA, QCFAR_LAMBDA_TUNED, QCFAR_MU);
            default:
                throw new IllegalArgumentException("Unsupported cloud policy: " + policy);
        }
    }

    private static QEdgeBroker createQuantumEdgeBroker(String policy, long expSeed) throws Exception {
        switch (policy) {
            case "Lottery":
                return new QEdgeBroker("QEdgeBrokerLottery");
            case "LotterySeeded":
                return new QEdgeBrokerLotterySeeded("QEdgeBrokerLotterySeeded", new Random(2 * expSeed));
            case "FCFS":
                return new QEdgeBrokerFCFS("QEdgeBrokerFCFS");
            case "LoadAware":
                return new QEdgeBrokerLoadAware("QEdgeBrokerLoadAware");
            case "QCLAR":
                return new QEdgeBrokerQCLAR("QEdgeBrokerQCLAR");
            case "QCLAAR":
                return new QEdgeBrokerQCLAAR("QEdgeBrokerQCLAAR");
            case "QCFAR":
                return new QEdgeBrokerQCFAR("QEdgeBrokerQCFAR",
                        QCFAR_ALPHA, QCFAR_BETA, QCFAR_GAMMA, QCFAR_LAMBDA_DEFAULT);
            case "QCFAR20":
                return new QEdgeBrokerQCFAR("QEdgeBrokerQCFAR20",
                        QCFAR_ALPHA, QCFAR_BETA, QCFAR_GAMMA, QCFAR_LAMBDA_TUNED);
            case "QCFARF":
                return new QEdgeBrokerQCFARF("QEdgeBrokerQCFARF",
                        QCFAR_ALPHA, QCFAR_BETA, QCFAR_GAMMA, QCFAR_LAMBDA_TUNED, QCFAR_MU);
            default:
                throw new IllegalArgumentException("Unsupported edge policy: " + policy);
        }
    }

    /**
     * QNodeSelectionLottery with the random stream passed in. The ticket
     * rule, the bounds kept between calls and the order of the two draws
     * are as in the released class; only "new Random()" is replaced.
     */
    static class SeededLotterySelection {
        private final Random random;
        double weightQuantumVolume;
        double weightClops;
        double minQuantumVolume = Double.MAX_VALUE;
        double maxQuantumVolume = Double.MIN_VALUE;
        double minClops = Double.MAX_VALUE;
        double maxClops = Double.MIN_VALUE;

        SeededLotterySelection(double weightQuantumVolume, double weightClops, Random random) {
            this.weightQuantumVolume = weightQuantumVolume;
            this.weightClops = weightClops;
            this.random = random;
        }

        QNode selectQNode(List<? extends QNode> qNodeList) {
            int totalTickets = calculateTotalTickets(qNodeList);
            int randomTicket = generateRandomTicket(totalTickets);
            List<QNode> potentialWinners = new ArrayList<QNode>();
            int cumulativeTickets = 0;
            for (QNode qNode : qNodeList) {
                cumulativeTickets += calculateTicketsForQNode(qNode, qNodeList);
                if (cumulativeTickets >= randomTicket) {
                    potentialWinners.add(qNode);
                    break;
                }
            }
            if (!potentialWinners.isEmpty()) {
                return potentialWinners.get(random.nextInt(potentialWinners.size()));
            }
            return null;
        }

        private int calculateTotalTickets(List<? extends QNode> qNodeList) {
            int totalTickets = 0;
            for (QNode qNode : qNodeList) {
                totalTickets += calculateTicketsForQNode(qNode, qNodeList);
            }
            return totalTickets;
        }

        private int calculateTicketsForQNode(QNode qNode, List<? extends QNode> qNodeList) {
            int numIdenticalNodes = 0;
            if (qNodeList.size() == 1) {
                return 1;
            }
            for (QNode node : qNodeList) {
                double quantumVolume = node.getQuantumVolume();
                double clops = node.getCLOPS();
                minQuantumVolume = Math.min(minQuantumVolume, quantumVolume);
                maxQuantumVolume = Math.max(maxQuantumVolume, quantumVolume);
                minClops = Math.min(minClops, clops);
                maxClops = Math.max(maxClops, clops);
                if (quantumVolume == qNode.getQuantumVolume() && clops == qNode.getCLOPS()) {
                    numIdenticalNodes++;
                }
            }
            if (numIdenticalNodes > 1) {
                return numIdenticalNodes;
            }
            double normalizedQuantumVolume = normalizeValue(qNode.getQuantumVolume(), minQuantumVolume, maxQuantumVolume);
            double normalizedClops = normalizeValue(qNode.getCLOPS(), minClops, maxClops);
            double weightedSum = (weightQuantumVolume * normalizedQuantumVolume) + (weightClops * normalizedClops);
            int minTickets = 1;
            int maxTickets = 100;
            return (int) Math.round((weightedSum * (maxTickets - minTickets)) + minTickets);
        }

        private double normalizeValue(double value, double minValue, double maxValue) {
            return (value - minValue) / (maxValue - minValue);
        }

        private int generateRandomTicket(int totalTickets) {
            if (totalTickets == 1) {
                return 1;
            } else if (totalTickets <= 0) {
                return 0;
            }
            return random.nextInt(totalTickets) + 1;
        }
    }

    /** QEdgeBroker.processQTaskSubmit with the seeded selection; otherwise unchanged. */
    @SuppressWarnings("unchecked")
    static class QEdgeBrokerLotterySeeded extends QEdgeBroker {
        private final Random random;

        QEdgeBrokerLotterySeeded(String name, Random random) throws Exception {
            super(name);
            this.random = random;
        }

        @Override
        protected void processQTaskSubmit(SimEvent ev) {
            int[] data = (int[]) ev.getData();
            int qDatacenter = data[0];
            List<QTask> submittedQTasks = new ArrayList<QTask>();
            List<QTask> failedQTasks = new ArrayList<QTask>();

            List<? extends QNode> qNodeList = getQDatacenterCharacteristicsList().get(qDatacenter).getQNodeList();
            setQNodeList(qNodeList);
            SeededLotterySelection selection = new SeededLotterySelection(0.5, 0.5, random);
            QNode qNode;
            for (QTask qTask : (List<QTask>) getQTaskList()) {
                qNode = null;
                if (qTask.getQNodeId() == -1) {
                    List<? extends QNode> preQNodes = preScheduleQTask((List<QNode>) qNodeList, qTask);
                    if (!preQNodes.isEmpty()) {
                        qNode = selection.selectQNode(preQNodes);
                        qTask.setQNodeId(qNode.getId());
                    }
                } else {
                    qNode = QNodeList.getById(getQNodeList(), qTask.getQNodeId());
                    if (qNode == null) {
                        continue;
                    }
                }
                if (qNode != null) {
                    if (verifyConstraints(qNode, qTask, submittedQTasks)) {
                        sendNow(qNode.getQDatacenter().getId(), iQuantumTags.QTASK_SUBMIT, qTask);
                        numQTaskSubmitted++;
                        submittedQTasks.add(qTask);
                    } else {
                        qTask.setBrokerId(-1);
                        failedQTasks.add(qTask);
                        numQTaskFailed++;
                    }
                } else {
                    qTask.setBrokerId(-1);
                    failedQTasks.add(qTask);
                    numQTaskFailed++;
                }
            }
            sendNow(getCloudGateway().getId(), iQuantumTags.OFFLOAD_QTASK_FROM_EDGE, failedQTasks);
            getQTaskList().removeAll(submittedQTasks);
            getQTaskList().removeAll(failedQTasks);
        }
    }

    /** QCloudBroker.processQTaskSubmit with the seeded selection; otherwise unchanged. */
    @SuppressWarnings("unchecked")
    static class QCloudBrokerLotterySeeded extends QCloudBroker {
        private final Random random;

        QCloudBrokerLotterySeeded(String name, Random random) throws Exception {
            super(name);
            this.random = random;
        }

        @Override
        protected void processQTaskSubmit(SimEvent ev) {
            int[] data = (int[]) ev.getData();
            int qDatacenter = data[0];
            List<QTask> submittedQTasks = new ArrayList<QTask>();
            List<QTask> failedQTasks = new ArrayList<QTask>();

            List<? extends QNode> qNodeList = getQDatacenterCharacteristicsList().get(qDatacenter).getQNodeList();
            setQNodeList(qNodeList);
            SeededLotterySelection selection = new SeededLotterySelection(0.5, 0.5, random);
            QNode qNode;
            for (QTask qTask : (List<QTask>) getQTaskList()) {
                qNode = null;
                if (qTask.getQNodeId() == -1) {
                    List<? extends QNode> preQNodes = preScheduleQTask((List<QNode>) qNodeList, qTask);
                    if (preQNodes.size() > 1) {
                        qNode = selection.selectQNode(preQNodes);
                        qTask.setQNodeId(qNode.getId());
                    } else if (preQNodes.size() == 1) {
                        qNode = preQNodes.get(0);
                        qTask.setQNodeId(qNode.getId());
                    }
                } else {
                    qNode = QNodeList.getById(getQNodeList(), qTask.getQNodeId());
                    if (qNode == null) {
                        continue;
                    }
                }
                if (qNode != null) {
                    if (verifyConstraints(qNode, qTask, submittedQTasks)) {
                        sendNow(qNode.getQDatacenter().getId(), iQuantumTags.QTASK_SUBMIT, qTask);
                        numQTaskSubmitted++;
                        submittedQTasks.add(qTask);
                    }
                } else {
                    failedQTasks.add(qTask);
                    numQTaskFailed++;
                }
            }
            getQTaskList().removeAll(submittedQTasks);
            getQTaskList().removeAll(failedQTasks);
        }
    }

    // -------------------------------------------------
    // Workload and datacenters (as in the released runner)
    // -------------------------------------------------

    private static List<QTask> createQTaskList(String datasetFile, QBroker qBroker, boolean applyStress)
            throws IOException {
        List<QTask> qTaskList = new ArrayList<QTask>();
        Path datasetPath = Paths.get(System.getProperty("user.dir"), DATASET_DIR, datasetFile);
        List<QTask> imported = new QTaskImporter().importQTasksFromCsv(datasetPath.toString());
        for (int i = 0; i < imported.size(); i++) {
            QTask original = imported.get(i);
            if (applyStress) {
                qTaskList.add(createStressTransformedTask(original, i, qBroker.getId()));
            } else {
                original.setBrokerId(qBroker.getId());
                original.setQNodeId(-1);
                qTaskList.add(original);
            }
        }
        return qTaskList;
    }

    private static QTask createStressTransformedTask(QTask original, int index, int brokerId) {
        int bucket = index % 10;
        int newLayers = original.getNumLayers();
        int newShots = original.getNumShots();
        if (bucket < 5) {
            newLayers = Math.max(10, original.getNumLayers() / 2);
            newShots = Math.max(500, original.getNumShots() / 2);
        } else if (bucket >= 8) {
            newLayers = original.getNumLayers() * 3;
            newShots = original.getNumShots() * 3;
        }
        QTask transformed = new QTask(
                original.getQTaskId(),
                original.getNumQubits(),
                newLayers,
                newShots,
                new ArrayList<String>(original.getGateSet()),
                original.getQubitTopology()
        );
        transformed.setBrokerId(brokerId);
        transformed.setQNodeId(-1);
        return transformed;
    }

    private static QEdgeDatacenter createQEDatacenter(String name) throws Exception {
        List<QNode> nodes = new ArrayList<QNode>();
        for (int i = 0; i < EDGE_NODE_IDS.length; i++) {
            nodes.add(IBMQNode.createNode(EDGE_NODE_IDS[i], EDGE_BACKENDS[i], new QTaskSchedulerSpaceShared()));
        }
        return new QEdgeDatacenter(name, new QDatacenterCharacteristics(nodes, 0.0, 1.6));
    }

    private static QCloudDatacenter createQCDatacenter(String name) throws Exception {
        List<QNode> nodes = new ArrayList<QNode>();
        for (int i = 0; i < CLOUD_NODE_IDS.length; i++) {
            QNode node = IBMQNode.createNode(CLOUD_NODE_IDS[i], CLOUD_BACKENDS_HETEROGENEOUS[i],
                    new QTaskSchedulerSpaceShared());
            node.setCLOPS(CLOUD_CLOPS[i]);
            node.setQuantumVolume(CLOUD_QV[i]);
            nodes.add(node);
        }
        return new QCloudDatacenter(name, new QDatacenterCharacteristics(nodes, 0.0, 1.6));
    }

    private static String shortDatasetName(String datasetFile) {
        int idx = datasetFile.indexOf("-Set");
        if (idx < 0) {
            throw new IllegalArgumentException("Unexpected dataset name: " + datasetFile);
        }
        return datasetFile.substring(idx + 1, idx + 6);
    }
}
