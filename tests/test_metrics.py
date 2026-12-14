import unittest
from service.metrics import ServiceMetrics


class MetricsTests(unittest.TestCase):
    def test_histogram_is_cumulative_and_does_not_store_arbitrary_paths(self):
        metrics = ServiceMetrics()
        metrics.observe("/v1/answer", 200, .2)
        metrics.observe("/v1/answer", 503, 2.)
        metrics.observe('/private/customer?id=secret"', 404, .01)
        text = metrics.render()
        self.assertNotIn("secret", text)
        self.assertIn('route="other",status="404"', text)
        self.assertIn('route="/v1/answer",le="0.25"} 1', text)
        self.assertIn('route="/v1/answer",le="2.5"} 2', text)
        self.assertIn('route="/v1/answer",le="+Inf"} 2', text)
        self.assertIn('support_http_duration_seconds_sum{route="/v1/answer"} 2.200000', text)

    def test_outcomes_are_bounded_and_inflight_is_a_gauge(self):
        metrics = ServiceMetrics()
        metrics.active(1)
        metrics.outcome("out_of_scope")
        metrics.outcome("private text")
        self.assertIn("support_rag_inflight 1", metrics.render())
        metrics.active(-1)
        self.assertIn("support_rag_inflight 0", metrics.render())
        self.assertNotIn("private text", metrics.render())
        self.assertIn('action="out_of_scope"} 1', metrics.render())


if __name__ == "__main__":
    unittest.main()
