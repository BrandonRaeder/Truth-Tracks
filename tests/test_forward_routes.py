from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from evaluate_sumo_traffic import routes


class ForwardRouteTests(unittest.TestCase):
    def test_dead_end_does_not_force_a_turnaround(self):
        class Edge:
            def __init__(self,name,a,b):self.name=name;self.a=a;self.b=b;self.outgoing={}
            def getID(self):return self.name
            def getFromNode(self):return self.a
            def getToNode(self):return self.b
            def getFunction(self):return ''
            def allows(self,kind):return True
            def getLength(self):return 100.
            def getOutgoing(self):return self.outgoing
        a=Edge('a',0,1);b=Edge('b',1,2);reverse=Edge('reverse',2,1)
        lane=SimpleNamespace(allows=lambda kind:True)
        straight=SimpleNamespace(getDirection=lambda:'s',getFromLane=lambda:lane,getToLane=lambda:lane)
        turn=SimpleNamespace(getDirection=lambda:'t',getFromLane=lambda:lane,getToLane=lambda:lane)
        a.outgoing={b:[straight]};b.outgoing={reverse:[turn]};reverse.outgoing={b:[turn]}
        result=routes(SimpleNamespace(getEdges=lambda:[a,b,reverse]),5,42)
        self.assertEqual(result,[['a','b']]*5)


if __name__=='__main__':unittest.main()
