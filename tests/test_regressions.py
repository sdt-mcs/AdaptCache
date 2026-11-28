import ast
import importlib.util
import unittest
from pathlib import Path
import numpy as np
from acsim.env import RescueEnv, Group, knapsack
from acsim import scenario as S
from acsim.heuristics import RulePhasePolicy, GreedyPolicy


class SimulatorTests(unittest.TestCase):
    def test_busy_cpu_cannot_start_next_task_early(self):
        from acsim.env import Copy
        e=RescueEnv();e.cpu_free[0]=10.
        g=Group(0.,30.,2,0,1e6,1e9)
        e.queues[0].append(Copy(g,0.,1))
        e._run_cpu(0,1.)
        self.assertEqual(len(e.queues[0]),1)
        self.assertEqual(len(e.events),0)

    def test_syntax(self):
        for p in Path(__file__).resolve().parents[1].rglob('*.py'):
            ast.parse(p.read_text(encoding='utf-8'))

    def test_duplicate_order_independent(self):
        for fins in [(4.,1.), (1.,4.)]:
            e=RescueEnv(); g=Group(0.,5.,4,0,1e6,1e9); g.n_copies=2; g.dual=True
            for f in fins: e._resolve(g,f)
            self.assertEqual(e.m['done'],0)
            e._flush_events(5.)
            self.assertEqual(e.m['done'],1)
            self.assertEqual(e.m['lat_sum'],1.)
            self.assertEqual(e.m['dual_ok'],1)

    def test_late_and_drop_are_deadline_capped(self):
        for fin in [None,20.]:
            e=RescueEnv(); g=Group(0.,5.,4,0,1e6,1e9)
            e._resolve(g,fin); e._flush_events(5.)
            self.assertEqual(e.m['lat_sum'],5.)
            self.assertEqual(e.m['done'],0)
            self.assertEqual(e.m['resolved'],1)

    def test_one_failed_duplicate_does_not_prevent_success(self):
        e=RescueEnv(); g=Group(0.,5.,4,0,1e6,1e9);g.n_copies=2
        e._resolve(g,None);e._resolve(g,2.);e._flush_events(5.)
        self.assertEqual(e.m['done'],1);self.assertEqual(e.m['resolved'],1)

    def test_energy_exhaustion(self):
        e=RescueEnv({'T':2});e.energy_left[:]=0.; before=e.upos.copy()
        e.step(np.ones(e.M,dtype=int))
        np.testing.assert_array_equal(e.upos,before)
        self.assertFalse(e.active.any());self.assertFalse(e.cov.any())
        self.assertTrue((e.energy_left>=0).all())

    def test_shared_prefetch_is_delayed_and_uses_backhaul(self):
        e=RescueEnv({'T':100});e.cache[:]=False
        target=np.zeros(S.K,dtype=bool);target[0]=True
        e.step(np.zeros(e.M,dtype=int),cache_override={0:target})
        self.assertFalse(e.cache[0,0]);self.assertIsNotNone(e.pending_cache[0])
        self.assertGreater(e.bh_free[0],1.)
        finish=e.pending_cache[0][0];e._activate_prefetch(finish)
        self.assertTrue(e.cache[0,0]);self.assertIsNone(e.pending_cache[0])
        self.assertEqual(e.m['n_updates'],1)

    def test_override_count_in_ideal_mode(self):
        e=RescueEnv({'T':2,'prefetch':'ideal'});target=np.zeros(S.K,dtype=bool)
        e.step(np.zeros(e.M,dtype=int),cache_override={0:target})
        self.assertEqual(e.m['n_updates'],1)

    def test_hover_movement(self):
        e=RescueEnv({'T':2});e.upos[:]=[500.,500.]
        e.step(np.zeros(e.M,dtype=int))
        expected=np.array([500.,500.])-5/np.sqrt(2)
        np.testing.assert_allclose(e.upos,np.tile(expected,(e.M,1)))

    def test_legacy_direction(self):
        e=RescueEnv({'T':2,'movement':'direction'});before=e.upos.copy()
        e.step(np.zeros(e.M,dtype=int));np.testing.assert_array_equal(e.upos,before)

    def test_history_has_non_aliasing_slot(self):
        for W in [50,100,200,300]:
            e=RescueEnv({'W':W});self.assertGreater(e.Wmax,W)
            self.assertNotEqual((W-W)%e.Wmax,W%e.Wmax)

    def test_terminal_rewards_include_pending_success(self):
        e=RescueEnv({'T':1})
        e._generate_and_offload=lambda:None
        g=Group(0.,5.,4,0,1e6,1e9);e._resolve(g,2.)
        _,_,r,done=e.step(np.zeros(e.M,dtype=int))
        self.assertTrue(done);self.assertEqual(e.m['done'],1)
        self.assertEqual(e.m['resolved'],1);self.assertEqual(e.r_task,40.)
        self.assertAlmostEqual(r,e.summary()['reward'])

    def test_smoke_controllers(self):
        for policy in [GreedyPolicy(),RulePhasePolicy()]:
            e=RescueEnv({'T':12},seed=5);o,s=e.reset(seed=10)
            done=False
            while not done:
                o,s,r,done=e.step(**policy.act(e,o,s))
            self.assertEqual(e.m['gen'],e.m['resolved'])
            self.assertTrue(np.isfinite(list(e.summary()[k] for k in ['latency','completion','reward'])).all())

    def test_knapsack_feasible(self):
        c=knapsack(np.arange(S.K),S.SIZE_MB)
        self.assertLessEqual(S.SIZE_MB[c].sum(),S.C_MAX_MB)


@unittest.skipUnless(importlib.util.find_spec('torch'), 'PyTorch not installed')
class LearningTests(unittest.TestCase):
    def test_terminal_replay_and_training(self):
        from acsim.marl import ValueLearner
        from acsim.pg import MAPPO,MADDPG
        from run import run_episode
        for policy in [ValueLearner(3,batch=2,train_every=1),MAPPO(3),MADDPG(3,batch=2,train_every=1)]:
            e=RescueEnv({'T':4})
            run_episode(e,policy,1,True,True)
            if hasattr(policy,'buf'):
                self.assertEqual(policy.buf.done[3],1.)
            if hasattr(policy,'B_done'):
                self.assertEqual(policy.B_done[3],1.)

    def test_seqdqn_reload_preserves_frozen_policy(self):
        import tempfile
        import torch
        from types import SimpleNamespace
        from acsim.marl import ValueLearner
        from run import load_policy
        stage1=ValueLearner(3,'move',None,seed=42)
        stage2=ValueLearner(3,'cacheonly',None,seed=43,frozen_move=stage1)
        o=RescueEnv().obs()
        with tempfile.TemporaryDirectory() as d:
            torch.save({'stage1':stage1.state_dict(),'stage2':stage2.state_dict()},Path(d)/'model.pt')
            restored=load_policy(SimpleNamespace(method='seqdqn',M=3,seed=0),d)
            np.testing.assert_array_equal(restored.frozen_move.greedy(o),stage1.greedy(o))
            np.testing.assert_array_equal(restored.greedy(o),stage2.greedy(o))


if __name__=='__main__': unittest.main()
