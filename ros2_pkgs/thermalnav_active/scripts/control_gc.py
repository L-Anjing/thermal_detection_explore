"""Keep full cyclic-heap scans outside active wheel-control actions.

Reference counting and automatic young-generation collection remain enabled.
The full heap is collected only after a zero command at a measured stop.
"""
import gc
import time


class IdleCollections:
    def __init__(self,clock=time.monotonic,interval=5.):
        self.clock=clock;self.interval=interval;self.last=-float('inf')
        self.thresholds=gc.get_threshold();self.enabled=gc.isenabled();self.active=True;self.closed=False
        self.started={};self.generations={i:dict(count=0,total_ms=0.,max_ms=0.) for i in range(3)}
        self.active_full=0;self.idle_full=0
        if self.enabled:gc.set_threshold(self.thresholds[0],self.thresholds[1],1000000000)
        self.callback=self._event;gc.callbacks.append(self.callback)

    def _event(self,phase,info):
        generation=info['generation'];now=time.perf_counter()
        if phase=='start':self.started[generation]=now
        elif generation in self.started:
            elapsed=(now-self.started.pop(generation))*1000.;row=self.generations[generation]
            row['count']+=1;row['total_ms']+=elapsed;row['max_ms']=max(row['max_ms'],elapsed)
            if generation==2 and self.active:self.active_full+=1

    def maintain(self,idle,stop):
        self.active=not idle
        if not self.enabled or not idle or self.clock()-self.last<self.interval:return
        stop() # Mandatory zero publication before any full-heap pause.
        self.last=self.clock();gc.collect(2);self.idle_full+=1

    def diagnostic(self):
        return dict(full_collection_deferred=self.enabled,active_full_collections=self.active_full,
                    idle_full_collections=self.idle_full,generations={str(k):dict(v) for k,v in self.generations.items()})

    def close(self):
        if self.closed:return
        self.closed=True
        if self.callback in gc.callbacks:gc.callbacks.remove(self.callback)
        if self.enabled:gc.set_threshold(*self.thresholds)
