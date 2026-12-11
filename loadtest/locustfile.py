"""API load: console-style reads plus incident submissions. Tokens come from the environment."""

import os
import random

from locust import HttpUser, between, task


class Analyst(HttpUser):
    wait_time = between(0.5, 2)

    def on_start(self):
        self.viewer = {"Authorization": "Bearer " + os.environ["TOKEN_VIEWER"]}
        self.admin = {"Authorization": "Bearer " + os.environ["TOKEN_ADMIN"]}
        self.ids = [c["case_id"] for c in self.client.get("/cases?status=escalated", headers=self.viewer).json()] or \
                   [c["case_id"] for c in self.client.get("/cases", headers=self.viewer).json()[:200]]

    @task(3)
    def queue(self):
        self.client.get("/cases?status=awaiting_approval", headers=self.viewer, name="/cases?status=")

    @task(5)
    def case(self):
        self.client.get(f"/cases/{random.choice(self.ids)}", headers=self.viewer, name="/cases/{id}")

    @task(1)
    def submit(self):
        self.client.post("/incidents", json={"org_id": "999", "incident_id": str(random.randrange(10**9))},
                         headers=self.admin)

    @task(1)
    def health(self):
        self.client.get("/healthz")
