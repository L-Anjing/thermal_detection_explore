import math,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from navigation_control import ForwardTracker,wrap


class NavigationTests(unittest.TestCase):
    def run_goal(self,angle,observe=-.7):
        tracker=ForwardTracker();tracker.begin(observe,True)
        pose=[0.,0.,0.];target=(1.5*math.cos(angle),1.5*math.sin(angle));trace=[]
        for _ in range(1400):
            destination=target if math.dist(pose[:2],target)>.20 else None
            v,w=tracker.step(pose,destination,True,dt=.1)
            trace.append((tracker.phase,v,w,pose[:]))
            self.assertGreaterEqual(v,0.);self.assertLessEqual(v,.35);self.assertLessEqual(abs(w),.4)
            if abs(wrap(math.atan2(target[1]-pose[1],target[0]-pose[0])-pose[2]))>.5 and destination is not None:self.assertEqual(v,0.)
            pose[0]+=v*math.cos(pose[2])*.1;pose[1]+=v*math.sin(pose[2])*.1;pose[2]=wrap(pose[2]+w*.1)
            if tracker.phase=='LOOK':break
        self.assertEqual(tracker.phase,'LOOK');self.assertLess(math.dist(pose[:2],target),.23)
        self.assertLess(abs(wrap(pose[2]-observe)),.13)
        return trace

    def test_front_side_rear_and_rear(self):
        for angle in (0.,2.2,math.pi,-2.2):
            with self.subTest(angle=angle):
                trace=self.run_goal(angle)
                if abs(angle)>1.:self.assertEqual(trace[0][0],'ALIGN');self.assertEqual(trace[0][1],0.)

    def test_narrow_rotation_blocked(self):
        t=ForwardTracker();t.begin(math.pi,True)
        for _ in range(30):self.assertEqual(t.step((0.,0.,0.),(-1.,0.),False),(0.,0.));self.assertEqual(t.phase,'BLOCKED')
        self.assertEqual(t.step((0.,0.,0.),(-1.,0.),True)[0],0.)
        self.assertEqual(t.phase,'ALIGN')

    def test_large_new_tangent_stops_and_realigns(self):
        t=ForwardTracker();t.begin(0.,True)
        for _ in range(8):t.step((0.,0.,0.),(2.,0.),True)
        self.assertGreater(t.v,0.)
        self.assertEqual(t.step((0.,0.,0.),(-1.,0.),True)[0],0.)
        self.assertEqual(t.phase,'ALIGN')

    def test_waits_for_measured_stop_before_spin(self):
        t=ForwardTracker();t.begin(math.pi,False)
        self.assertEqual(t.step((0.,0.,0.),None,True,.2),(0.,0.))
        self.assertEqual(t.phase,'FINAL_ALIGN')
        self.assertNotEqual(t.step((0.,0.,0.),None,True,.01)[1],0.)

if __name__=='__main__':unittest.main()
