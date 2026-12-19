import copy
import unittest

from workbench.jobs.auto_evaluation import (paired_restart_unoccupied,
    transient_inference_capacity_failure, verified_parallel_argv_start_failure)


class VerifiedStageLaunchFailure(unittest.TestCase):
    def setUp(self):
        self.sha="a"*64
        self.path="/research/train003/step020000/checkpoint"
        self.msg="[Errno 7] Argument list too long: '/nvme3/envs/b1k2026-sim/bin/python'"
        self.config=dict(scope="stage",seed=52,capture_job_id="capture",stage_budget_steps=2000,
                          stage_selection=dict(stage_ids=["task040_stage"],execution="independent",language="task"))
        self.request=dict(checkpoint=self.path,checkpoint_sha256=self.sha,
                          task="make_microwave_popcorn",policy_endpoints=[{},{}],
                          **{k:v for k,v in self.config.items() if k!="scope"})
        self.receipt=dict(id="auto-original",state="failed",message=self.msg,
                          error_phase="evaluation_start",error_type="OSError",
                          request={"evaluation":self.request})
        self.item=dict(state="review",pipeline_id="auto-original",checkpoint_sha256=self.sha,message=self.msg)

    def verified(self, pipelines=None,evaluations=None):
        return verified_parallel_argv_start_failure(self.receipt,self.item,self.path,self.config,
            [self.receipt] if pipelines is None else pipelines, [] if evaluations is None else evaluations)

    def test_exact_terminal_start_error_is_restartable(self):
        self.assertTrue(self.verified())

    def test_different_failure_or_identity_is_never_replayed(self):
        for key,val in (("state","submitted"),("error_phase","evaluation_prepare"),("error_type","ValueError"),
                        ("evaluation_id","already-executed"),("message","other issue"),("id","other-pipeline")):
            old=copy.deepcopy(self.receipt)
            try:
                self.receipt[key]=val
                self.assertFalse(self.verified(),key)
            finally:
                self.receipt=old
        self.receipt["request"]["evaluation"]["checkpoint_sha256"]="b"*64
        self.assertFalse(self.verified())

    def test_active_duplicate_fails_and_other_stage_can_continue(self):
        new=dict(id="auto-other",state="starting",request={"evaluation":copy.deepcopy(self.request)})
        self.assertFalse(self.verified(pipelines=[self.receipt,new]))
        new["request"]["evaluation"]["stage_selection"]["stage_ids"]=["different"]
        self.assertTrue(self.verified(pipelines=[self.receipt,new]))
        self.assertFalse(self.verified(evaluations=[dict(state="running",checkpoint=self.path)]))
        row=dict(state="complete",checkpoint=self.path,
                 stage_plan={"selection":copy.deepcopy(self.config["stage_selection"])})
        self.assertFalse(self.verified(evaluations=[row]))

    def test_paired_retry_ignores_unpaired_results_but_not_a_matching_result(self):
        pairs={"301":42}
        old=dict(id="orig")
        done=dict(state="complete",checkpoint=self.path,checkpoint_sha256=self.sha,
                  evaluation_request={"paired_instance_seeds":None})
        self.assertTrue(paired_restart_unoccupied(old,self.sha,self.path,pairs,[done],[]))
        done["evaluation_request"]["paired_instance_seeds"]=pairs
        self.assertFalse(paired_restart_unoccupied(old,self.sha,self.path,pairs,[done],[]))
        current=dict(state="starting",checkpoint=self.path,checkpoint_sha256=self.sha)
        self.assertFalse(paired_restart_unoccupied(old,self.sha,self.path,pairs,[current],[]))

    def test_capacity_retry_requires_exact_prestart_receipt(self):
        output="/research/train003"
        o=copy.deepcopy(self.receipt)
        o.update(error_phase="evaluation_prepare",error_type="ValueError",
                 message="推理服务会话容量不足；旧版仅支持单环境，请启动新版共享服务（最多 4 环境）")
        o["request"]["evaluation"]["policy_port"]=5580
        self.assertEqual(transient_inference_capacity_failure(o,self.item,dict(output=output),20000),5580)
        o["evaluation_id"]="must-not-retry"
        self.assertIsNone(transient_inference_capacity_failure(o,self.item,dict(output=output),20000))
