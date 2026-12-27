# Kubernetes deployment: autoscaling demo

Two runs on the development laptop (Intel Core i7-2620M, 2 cores / 4 threads, 8 GB RAM,
Ubuntu 24.04) with a single-node [kind](https://kind.sigs.k8s.io/) cluster (Kubernetes
1.37.0), metrics-server v0.9.0 and the manifests in [`k8s/`](../k8s). The second run was made
from a fresh clone of the repository, following the README.

## Reproduce it

```bash
make k8s-up                                   # build the image, create the cluster, install metrics-server, deploy
kubectl get hpa superconductor-tc --watch     # terminal 1: watch the autoscaler
make load-test                                # terminal 2: 8 concurrent clients, POST /predict, 120 s
make k8s-down                                 # delete the cluster
```

## Results

| Measure | Run 2: fresh clone, 28 December 2026 | Run 1: 23 December 2026 |
|---|---|---|
| Requests | 3,959 in 120 s, **0 failed** | 4,211 in 120 s, **0 failed** |
| Throughput on 2 pods | about 28 requests/s | about 29 requests/s |
| Throughput on 5 pods | about 43 requests/s, held to the end | peaked at 44.6 requests/s, then about 33 |
| Average throughput | 32.9 requests/s | 35.0 requests/s |
| Latency under overload | p50 198 ms, p90 447 ms, p99 956 ms, max 1.9 s | p50 194 ms, p90 408 ms, p99 716 ms, max 1.6 s |
| Scale-up | 2 → 5 pods 15 s after CPU reached 206% of the request | 2 → 5 pods about 25 s after the load started (CPU at 228%) |
| Scale-down | 5 → 4 → 2 pods about 90 s after the load stopped | 5 → 2 pods 60 s after the load stopped |
| Load balancing | all 5 pods, 16–26% of the requests each | all 5 pods, 17–25% each |

The target is 60% of each pod's CPU request. Scale-down waits for the configured 60 s
stabilization window, plus one or two 15 s metrics cycles.

**What this shows:** the autoscaler reacts within one metrics cycle, new pods receive
traffic only once their readiness probe passes, and no request failed while the replica
count changed (readiness probes plus `maxUnavailable: 0`).

**What it does not show:** proportional capacity gains. With 2.5 times the pods, throughput
grew about 1.5 times (from about 28 to about 43 requests/s), because all pods and the load
generator share the same 4 hardware threads of one laptop, so extra pods compete for the
same CPU. On a multi-node cluster each new pod brings its own CPU. The dip right after
scale-up (14–17 requests/s at 30–40 s in run 2) is the new pods starting and loading the
models. The latency figures include queueing under deliberate overload; a single
prediction takes about 50 ms on this laptop.

## Run 2: from a fresh clone (28 December 2026)

<p align="center">
  <img src="screenshots/kubernetes-hpa.png" width="760"
       alt="kubectl get hpa --watch: CPU jumps to 206% of the target, the replicas go from 2 to 5, and back to 2 after the load">
</p>

<p align="center">
  <img src="screenshots/kubernetes-load-test.png" width="760"
       alt="The load test: 3,959 requests and 0 errors, with the pods serving rising from 2 to 5">
</p>

### Autoscaler

```
NAME                REFERENCE                      TARGETS         MINPODS   MAXPODS   REPLICAS   AGE
superconductor-tc   Deployment/superconductor-tc   cpu: 2%/60%     2         5         2          91s
superconductor-tc   Deployment/superconductor-tc   cpu: 206%/60%   2         5         2          2m1s
superconductor-tc   Deployment/superconductor-tc   cpu: 295%/60%   2         5         5          2m16s
superconductor-tc   Deployment/superconductor-tc   cpu: 186%/60%   2         5         5          2m31s
superconductor-tc   Deployment/superconductor-tc   cpu: 163%/60%   2         5         5          2m46s
superconductor-tc   Deployment/superconductor-tc   cpu: 213%/60%   2         5         5          3m1s
superconductor-tc   Deployment/superconductor-tc   cpu: 224%/60%   2         5         5          3m16s
superconductor-tc   Deployment/superconductor-tc   cpu: 235%/60%   2         5         5          3m31s
superconductor-tc   Deployment/superconductor-tc   cpu: 220%/60%   2         5         5          3m46s
superconductor-tc   Deployment/superconductor-tc   cpu: 41%/60%    2         5         5          4m1s
superconductor-tc   Deployment/superconductor-tc   cpu: 8%/60%     2         5         5          4m16s
superconductor-tc   Deployment/superconductor-tc   cpu: 2%/60%     2         5         5          4m31s
superconductor-tc   Deployment/superconductor-tc   cpu: 2%/60%     2         5         5          4m46s
superconductor-tc   Deployment/superconductor-tc   cpu: 2%/60%     2         5         4          5m1s
superconductor-tc   Deployment/superconductor-tc   cpu: 2%/60%     2         5         2          5m17s
superconductor-tc   Deployment/superconductor-tc   cpu: 2%/60%     2         5         2          5m32s
```

### Load test

```
Load test: 8 workers -> POST http://localhost:30096/predict for 120 s
     10 s      275 ok      0 errors    27.5 req/s  2 pod(s) serving
     20 s      561 ok      0 errors    28.6 req/s  2 pod(s) serving
     30 s      700 ok      0 errors    13.9 req/s  2 pod(s) serving
     40 s      873 ok      0 errors    17.3 req/s  5 pod(s) serving
     50 s     1146 ok      0 errors    27.3 req/s  5 pod(s) serving
     60 s     1465 ok      0 errors    31.9 req/s  5 pod(s) serving
     70 s     1830 ok      0 errors    36.5 req/s  5 pod(s) serving
     80 s     2236 ok      0 errors    40.6 req/s  5 pod(s) serving
     90 s     2654 ok      0 errors    41.8 req/s  5 pod(s) serving
    100 s     3090 ok      0 errors    43.6 req/s  5 pod(s) serving
    110 s     3515 ok      0 errors    42.5 req/s  5 pod(s) serving
    120 s     3951 ok      0 errors    43.7 req/s  5 pod(s) serving

Requests: 3959 ok, 0 failed in 120 s
Throughput: 32.9 requests/s
Latency (ms): p50 198  p90 447  p99 956  max 1872
Requests per pod:
  superconductor-tc-d5484b945-454b6                1009  (25%)
  superconductor-tc-d5484b945-dtsn5                 618  (16%)
  superconductor-tc-d5484b945-f6rd6                 664  (17%)
  superconductor-tc-d5484b945-gffw9                 623  (16%)
  superconductor-tc-d5484b945-lj2g9                1045  (26%)
```

## Run 1 (23 December 2026)

### Autoscaler

```
NAME                REFERENCE                      TARGETS         MINPODS   MAXPODS   REPLICAS   AGE
superconductor-tc   Deployment/superconductor-tc   cpu: 1%/60%     2         5         2          5m48s
superconductor-tc   Deployment/superconductor-tc   cpu: 2%/60%     2         5         2          6m
superconductor-tc   Deployment/superconductor-tc   cpu: 228%/60%   2         5         2          6m16s
superconductor-tc   Deployment/superconductor-tc   cpu: 269%/60%   2         5         5          6m31s
superconductor-tc   Deployment/superconductor-tc   cpu: 241%/60%   2         5         5          6m46s
superconductor-tc   Deployment/superconductor-tc   cpu: 246%/60%   2         5         5          7m1s
superconductor-tc   Deployment/superconductor-tc   cpu: 241%/60%   2         5         5          7m16s
superconductor-tc   Deployment/superconductor-tc   cpu: 196%/60%   2         5         5          7m31s
superconductor-tc   Deployment/superconductor-tc   cpu: 191%/60%   2         5         5          7m46s
superconductor-tc   Deployment/superconductor-tc   cpu: 190%/60%   2         5         5          8m1s
superconductor-tc   Deployment/superconductor-tc   cpu: 165%/60%   2         5         5          8m16s
superconductor-tc   Deployment/superconductor-tc   cpu: 12%/60%    2         5         5          8m31s
superconductor-tc   Deployment/superconductor-tc   cpu: 1%/60%     2         5         5          8m46s
superconductor-tc   Deployment/superconductor-tc   cpu: 1%/60%     2         5         5          9m1s
superconductor-tc   Deployment/superconductor-tc   cpu: 1%/60%     2         5         5          9m16s
superconductor-tc   Deployment/superconductor-tc   cpu: 1%/60%     2         5         2          9m31s
superconductor-tc   Deployment/superconductor-tc   cpu: 1%/60%     2         5         2          10m
```

### Load test

```
Load test: 8 workers -> POST http://localhost:30096/predict for 120 s
     10 s      290 ok      0 errors    29.0 req/s  2 pod(s) serving
     20 s      497 ok      0 errors    20.7 req/s  2 pod(s) serving
     30 s      860 ok      0 errors    36.3 req/s  5 pod(s) serving
     40 s     1306 ok      0 errors    44.6 req/s  5 pod(s) serving
     50 s     1750 ok      0 errors    44.4 req/s  5 pod(s) serving
     60 s     2180 ok      0 errors    43.0 req/s  5 pod(s) serving
     70 s     2555 ok      0 errors    37.5 req/s  5 pod(s) serving
     80 s     2881 ok      0 errors    32.6 req/s  5 pod(s) serving
     90 s     3216 ok      0 errors    33.5 req/s  5 pod(s) serving
    100 s     3554 ok      0 errors    33.8 req/s  5 pod(s) serving
    110 s     3868 ok      0 errors    31.4 req/s  5 pod(s) serving
    120 s     4203 ok      0 errors    33.6 req/s  5 pod(s) serving

Requests: 4211 ok, 0 failed in 120 s
Throughput: 35.0 requests/s
Latency (ms): p50 194  p90 408  p99 716  max 1617
Requests per pod:
  superconductor-tc-d5484b945-7mdzj                 975  (23%)
  superconductor-tc-d5484b945-hxc4b                 750  (18%)
  superconductor-tc-d5484b945-q92vj                1046  (25%)
  superconductor-tc-d5484b945-s4zwb                 720  (17%)
  superconductor-tc-d5484b945-z9cbq                 720  (17%)
```

### Autoscaler events (`kubectl describe hpa superconductor-tc`)

```
Normal   SuccessfulRescale  New size: 2; reason: Current number of replicas below Spec.MinReplicas
Normal   SuccessfulRescale  New size: 5; reason: cpu resource utilization (percentage of request) above target
Normal   SuccessfulRescale  New size: 2; reason: All metrics below target
```

The first event is expected: the Deployment sets no replica count (the autoscaler owns it),
so it starts with one pod and the autoscaler raises it to the minimum of two. Warnings
about missing metrics during the first 30 s after deployment are also expected, before
metrics-server has measured the new pods.
