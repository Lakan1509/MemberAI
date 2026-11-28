from prometheus_client import CollectorRegistry, Counter, Histogram


class ServingMetrics:
    def __init__(self):
        self.registry = CollectorRegistry()
        self.latency = Histogram(
            "memberai_recommend_seconds", "Recommendation latency", ["variant"],
            buckets=(.001, .002, .005, .01, .02, .035, .05, .075, .1, .15, .2, .25, .5, 1, 2),
            registry=self.registry,
        )
        self.outcomes = Histogram(
            "member_ai_recommend_latency_ms", "Completed recommendation latency",
            ["variant", "fallback_triggered"],
            buckets=(5, 10, 25, 50, 100, 150, 200, 300, 500, 1000, 2000),
            registry=self.registry,
        )
        self.exposures = Counter(
            "member_ai_ab_exposure_total", "Durably recorded experiment exposures",
            ["experiment_id", "variant"], registry=self.registry,
        )
        self.llm_fallbacks = Counter(
            "member_ai_llm_fallback_total", "Durably recorded fallback responses",
            ["experiment_id"], registry=self.registry,
        )
        self.fallbacks = Counter(
            "memberai_fallbacks", "Recommendation fallbacks", ["reason"], registry=self.registry,
        )
        self.session_errors = Counter(
            "memberai_session_errors", "Redis errors", ["operation"], registry=self.registry,
        )
