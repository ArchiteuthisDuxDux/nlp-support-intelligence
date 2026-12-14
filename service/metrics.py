"""Bounded in-process Prometheus counters. No texts, IDs or arbitrary URL labels."""
from collections import Counter
from threading import Lock

BUCKETS = (.05, .1, .25, .5, 1, 2.5, 5, 10, 20, 40, 80, 160)
ROUTES = {"/", "/v1/classify", "/v1/retrieve", "/v1/answer", "/v1/knowledge", "/health/ready", "/health/live"}


class ServiceMetrics:
    def __init__(self):
        self.lock = Lock()
        self.requests = Counter()
        self.latencies = {}
        self.outcomes = Counter()
        self.inflight = 0

    def observe(self, route, status, seconds):
        route = route if route in ROUTES else "other"
        with self.lock:
            self.requests[(route, int(status))] += 1
            data = self.latencies.setdefault(route, {"count": 0, "sum": 0., "buckets": Counter()})
            data["count"] += 1
            data["sum"] += seconds
            for bound in BUCKETS:
                if seconds <= bound:
                    data["buckets"][bound] += 1

    def outcome(self, value):
        if value not in ("draft", "clarify", "out_of_scope", "unsupported", "escalate"):
            value = "other"
        with self.lock:
            self.outcomes[value] += 1

    def active(self, delta):
        with self.lock:
            self.inflight += delta

    def render(self):
        with self.lock:
            lines = ["# HELP support_http_requests_total HTTP responses since process start.",
                     "# TYPE support_http_requests_total counter"]
            for (route, status), count in sorted(self.requests.items()):
                lines.append(f'support_http_requests_total{{route="{route}",status="{status}"}} {count}')
            lines += ["# HELP support_http_duration_seconds HTTP request duration.",
                      "# TYPE support_http_duration_seconds histogram"]
            for route, data in sorted(self.latencies.items()):
                for bound in BUCKETS:
                    lines.append(f'support_http_duration_seconds_bucket{{route="{route}",le="{bound}"}} {data["buckets"][bound]}')
                lines.append(f'support_http_duration_seconds_bucket{{route="{route}",le="+Inf"}} {data["count"]}')
                lines.append(f'support_http_duration_seconds_count{{route="{route}"}} {data["count"]}')
                lines.append(f'support_http_duration_seconds_sum{{route="{route}"}} {data["sum"]:.6f}')
            lines += ["# TYPE support_rag_outcomes_total counter"]
            lines += [f'support_rag_outcomes_total{{action="{action}"}} {count}' for action, count in sorted(self.outcomes.items())]
            lines += ["# TYPE support_rag_inflight gauge", f"support_rag_inflight {self.inflight}"]
            return "\n".join(lines) + "\n"


METRICS = ServiceMetrics()
