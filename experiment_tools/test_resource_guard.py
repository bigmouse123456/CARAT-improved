import copy
import unittest
from resource_guard import parse_pmon,RiskGuard

def snapshot(**extra):
    s=dict(own_pid=[11],gpu_free_mib=24000,host_available_mib=200000,
        gpu_util_pct=91,memory_util_pct=3,memory_pressure_full_avg10=0,
        own_sm_pct=0,own_mem_pct=0,own_sm_sample_valid=True,own_mem_sample_valid=True,
        process_utilization_available=True,external_gpu_active_pids=[22])
    s.update(extra);return s

class GuardTests(unittest.TestCase):
    def test_missing_own_row_is_not_api_failure(self):
        p=parse_pmon('0 22 C 54 5 - -', [11], lambda p:{'state':'R'})
        self.assertEqual(p['own_sample_status'],'absent_this_sample')
        self.assertTrue(p['process_utilization_available'])
        self.assertTrue(p['own_sm_sample_valid'])
        g=RiskGuard()
        for t in range(0,100,3):self.assertEqual(g.evaluate(snapshot(**p),t),(None,None))
    def test_numeric_zero_is_valid(self):
        p=parse_pmon('0 11 C 0 0 - -\n0 22 C 54 5 - -',[11],lambda p:{'state':'R'})
        self.assertTrue(p['own_sm_sample_valid']);self.assertEqual(p['own_sample_status'],'numeric')
    def test_unsupported_is_distinct(self):
        p=parse_pmon('0 11 C - - - -',[11])
        self.assertFalse(p['process_utilization_available']);self.assertFalse(p['own_sm_sample_valid'])
    def test_compute_graphics_type_recognized(self):
        p=parse_pmon('0 11 C+G 20 2 - -',[11]);self.assertEqual(p['own_sm_pct'],20)
    def test_transient_high_activity_does_not_stop(self):
        g=RiskGuard()
        for t in range(0,30,3):
            sm=95 if t==12 else 35
            self.assertEqual(g.evaluate(snapshot(own_sm_pct=sm),t),(None,None))
    def test_sustained_high_activity_stops(self):
        g=RiskGuard();decisions=[g.evaluate(snapshot(own_sm_pct=75),t)[0] for t in range(0,22,3)]
        self.assertTrue(all(v is None for v in decisions[:5]));self.assertEqual(decisions[-1],'slowdown_risk')
    def test_below60_continues(self):
        g=RiskGuard()
        for t in range(0,100,3):self.assertEqual(g.evaluate(snapshot(own_sm_pct=59),t),(None,None))
    def test_no_external_activity_does_not_stop(self):
        g=RiskGuard()
        for t in range(0,100,3):self.assertEqual(g.evaluate(snapshot(own_sm_pct=99,external_gpu_active_pids=[]),t),(None,None))
    def test_instability_immediate(self):
        for extra in [dict(gpu_free_mib=3000),dict(host_available_mib=10000),dict(memory_pressure_full_avg10=11)]:
            self.assertEqual(RiskGuard().evaluate(snapshot(**extra),0)[0],'crash_risk')
    def test_measured60_immediate(self):
        self.assertEqual(RiskGuard().evaluate(snapshot(measured_other_slowdown_fraction=.6),0)[0],'slowdown_risk')
    def test_transient_missing_telemetry(self):
        g=RiskGuard()
        s=snapshot(process_utilization_available=False,own_sm_sample_valid=False,own_mem_sample_valid=False)
        for t in range(0,20,3):self.assertEqual(g.evaluate(copy.deepcopy(s),t),(None,None))
        self.assertEqual(g.evaluate(snapshot(),21),(None,None))
    def test_persistent_actual_interface_failure(self):
        g=RiskGuard();s=snapshot(process_utilization_available=False,own_sm_sample_valid=False,own_mem_sample_valid=False)
        self.assertEqual(g.evaluate(copy.deepcopy(s),0),(None,None))
        self.assertEqual(g.evaluate(copy.deepcopy(s),61)[0],'monitoring_unavailable')
    def test_old_samples_expire(self):
        g=RiskGuard();g.evaluate(snapshot(own_sm_pct=99),0)
        for t in range(30,60,3):self.assertEqual(g.evaluate(snapshot(own_sm_pct=20),t),(None,None))
    def test_health_only_before_spawn(self):
        self.assertEqual(RiskGuard().evaluate(snapshot(own_pid=[],process_utilization_available=False),0),(None,None))

if __name__=='__main__':unittest.main(verbosity=2)
