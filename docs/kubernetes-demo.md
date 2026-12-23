# Kubernetes deployment: autoscaling demo

Recorded on 23 December 2026 on the development laptop (Intel Core i7-2620M, 2 cores /
4 threads, 8 GB RAM, Ubuntu 24.04) with a single-node [kind](https://kind.sigs.k8s.io/)
cluster (Kubernetes 1.37.0), metrics-server v0.9.0 and the manifests in [`k8s/`](../k8s).

## Reproduce it

```bash
make k8s-up                                   # build the image, create the cluster, install metrics-server, deploy
kubectl get hpa superconductor-tc --watch     # terminal 1: watch the autoscaler
make load-test                                # terminal 2: 8 concurrent clients, POST /predict, 120 s
make k8s-down                                 # delete the cluster
```

## Results

| Measure | Result |
|---|---|
| Requests | 4,211 in 120 s, **0 failed** |
| Throughput | 35 requests/s on average (peak 44.6 requests/s over 10 s) |
| Latency under overload | p50 194 ms, p90 408 ms, p99 716 ms, max 1.6 s |
| Scale-up | 2 → 5 pods about 25 s after the load started (CPU at 228% of the request vs a 60% target) |
| Scale-down | 5 → 2 pods 60 s after the load stopped (the configured stabilization window) |
| Load balancing | all 5 pods served traffic: 23% and 25% for the two original pods, 17–18% for each of the three new pods (they joined about 25 s in) |

**What this shows:** the autoscaler reacts within one metrics cycle, new pods receive
traffic only once their readiness probe passes, and no request failed while the replica
count changed (readiness probes plus `maxUnavailable: 0`).

**What it does not show:** capacity gains. Throughput did not grow in proportion to the
replicas because all pods and the load generator share the same 4 hardware threads of one
laptop, so extra pods compete for the same CPU. On a multi-node cluster each new pod brings
its own CPU. The latency figures include queueing under deliberate overload; a single
prediction takes about 50 ms on this laptop.

## Raw output

### Autoscaler: `kubectl get hpa superconductor-tc --watch`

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

### Load test: `make load-test`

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

### Autoscaler events: `kubectl describe hpa superconductor-tc`

```
Normal   SuccessfulRescale  New size: 2; reason: Current number of replicas below Spec.MinReplicas
Normal   SuccessfulRescale  New size: 5; reason: cpu resource utilization (percentage of request) above target
Normal   SuccessfulRescale  New size: 2; reason: All metrics below target
```

The first event is expected: the Deployment sets no replica count (the autoscaler owns it),
so it starts with one pod and the autoscaler raises it to the minimum of two. Warnings
about missing metrics during the first 30 s after deployment are also expected, before
metrics-server has measured the new pods.
