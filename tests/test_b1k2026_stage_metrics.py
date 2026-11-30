import unittest
from benchmarks.b1k2026.stages.metrics import aggregate_stage_units


def unit(uid, statuses, execution="continuous", valid=True):
    return dict(unit_id=uid, execution=execution, valid=valid,
                stages=[dict(stage_id=chr(97+i),occurrence_id=str(i),status=s)
                        for i,s in enumerate(statuses)])


class StageMetricsTest(unittest.TestCase):
    def test_denominators(self):
        result=aggregate_stage_units([
            unit("1",["success","success","success"]),
            unit("2",["success","failed","not_reached"]),
            unit("3",["failed","not_reached","not_reached"]),
            unit("4",["not_reached"]*3,valid=False),
            unit("5",["success"],execution="independent"),
        ])
        full=result["units"][0]
        self.assertEqual((full["planned"],full["valid"],full["invalid"],full["success"]),(4,3,1,1))
        b=next(s for s in result["stages"] if s["stage_id"]=="b")
        self.assertEqual((b["valid"],b["attempted"],b["success"],b["not_reached"]),(3,2,1,1))
        self.assertEqual(b["attempted_success_rate"],0.5)
        self.assertEqual(result["transitions"][0]["conditional_success_rate"],0.5)
        self.assertEqual(result["units"][1]["success_rate"],1.0)

    def test_invalid_only(self):
        r=aggregate_stage_units([unit("1",["not_reached"],valid=False)])
        self.assertIsNone(r["units"][0]["success_rate"])

    def test_reject_bad_sequence(self):
        for statuses in (["not_reached"],["failed","success"],["success","not_reached"]):
            with self.assertRaises(ValueError):
                aggregate_stage_units([unit("1",statuses)])
        with self.assertRaises(ValueError):
            aggregate_stage_units([unit("1",["success"]),unit("1",["success"])])


if __name__=="__main__":
    unittest.main()
