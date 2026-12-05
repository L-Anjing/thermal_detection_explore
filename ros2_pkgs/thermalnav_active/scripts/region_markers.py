"""Read-only RViz view of the planner's actual region labels and portals.

Colors identify stable IDs, not room semantics or search completion. Unknown and
occupied cells are never filled; topology, coverage and planning stay untouched.
"""
import colorsys
import math
import numpy as np
from geometry_msgs.msg import Point
from visualization_msgs.msg import Marker, MarkerArray


def region_color(key):
    return colorsys.hsv_to_rgb((int(key)*.61803398875) % 1., .65, .95)


def region_markers(grid, manager, stamp, frame='odom', destination=None, fill_budget=40000, geometry=True):
    output=MarkerArray()
    def marker(ns, marker_id, kind, color, alpha=1.):
        m=Marker();m.header.frame_id=frame;m.header.stamp=stamp
        m.ns=ns;m.id=int(marker_id);m.type=kind;m.action=Marker.ADD
        m.pose.orientation.w=1.;m.lifetime.sec=3
        m.color.r,m.color.g,m.color.b=map(float,color);m.color.a=float(alpha)
        output.markers.append(m)
        return m
    # Full snapshots clear retired IDs and obsolete portals after split/merge.
    clear=marker('region_clear',0,Marker.CUBE,(1.,1.,1.));clear.action=Marker.DELETEALL
    topology=getattr(manager,'topology',None)
    labels=getattr(topology,'labels',None)
    if labels is None:return output
    if labels.shape != grid.log.shape:return output
    active=getattr(manager,'physical_region',getattr(manager,'active',0))
    target=topology.at(destination) if destination is not None else 0
    memory=getattr(manager,'memory',{})
    step=max(1,math.ceil(int(np.count_nonzero(labels))/max(1,fill_budget)))
    z=grid.floor+.14
    def point(x,y,height):return Point(x=float(x),y=float(y),z=float(height))
    def edge_points(mask):
        padded=np.pad(mask,1,constant_values=False);pairs=[]
        # Draw exact cell faces, including map edges, holes and shared seams.
        for dy,dx in ((-1,0),(1,0),(0,-1),(0,1)):
            neighbor=padded[1+dy:1+dy+mask.shape[0],1+dx:1+dx+mask.shape[1]]
            yy,xx=np.where(mask&~neighbor)
            for x,y in zip(xx,yy):
                left=grid.origin+int(x)*grid.res;bottom=grid.origin+int(y)*grid.res
                if dy:
                    height=bottom+(grid.res if dy>0 else 0.)
                    pairs.extend((point(left,height,z+.025),point(left+grid.res,height,z+.025)))
                else:
                    side=left+(grid.res if dx>0 else 0.)
                    pairs.extend((point(side,bottom,z+.025),point(side,bottom+grid.res,z+.025)))
        return pairs

    occupancy=grid.occupancy()
    for key in sorted(topology.rooms):
        mask=(labels==key)&(occupancy==0);yy,xx=np.where(mask)
        if not len(xx):continue
        color=region_color(key);record=memory.get(key,{})
        if geometry:
            fill=marker('region_fill',key,Marker.CUBE_LIST,color,.18)
            fill.scale.x=fill.scale.y=grid.res*.96;fill.scale.z=.012
            fill.points=[point(*grid.world((int(x),int(y))),z) for x,y in zip(xx[::step],yy[::step])]
            boundary=marker('region_boundary',key,Marker.LINE_LIST,color,.9)
            boundary.scale.x=.025;boundary.points=edge_points(mask)
            if key==active:
                here=marker('region_active',key,Marker.LINE_LIST,(1.,.55,0.))
                here.scale.x=.075;here.points=boundary.points
            if key==target and target!=active:
                goal=marker('region_destination',key,Marker.LINE_LIST,(1.,.15,.75))
                goal.scale.x=.06;goal.points=boundary.points
        if not geometry and key==active:
            flag=marker('region_active',key,Marker.LINE_LIST,(1.,.55,0.));flag.scale.x=.075
        if not geometry and key==target and target!=active:
            flag=marker('region_destination',key,Marker.LINE_LIST,(1.,.15,.75));flag.scale.x=.06
        label=marker('region_label',key,Marker.TEXT_VIEW_FACING,(1.,1.,1.))
        label.scale.z=.22
        cx,cy=xx.mean(),yy.mean();index=int(np.argmin((xx-cx)**2+(yy-cy)**2))
        label.pose.position=point(*grid.world((int(xx[index]),int(yy[index]))),grid.floor+.65)
        state=record.get('status',record.get('state','UNEXPLORED'))
        flags=(' [HERE]' if key==active else '')+(' [GOAL]' if key==target else '')
        name=topology.rooms[key].get('room_id',f'T{key:04d}')
        coverage=record.get('thermal_coverage')
        thermal=f'{coverage:.0%}' if isinstance(coverage,(int,float)) and math.isfinite(coverage) else 'n/a'
        label.text=f'{name} {state}{flags}\nA={len(xx)*grid.res**2:.1f}m2  Thermal={thermal}'
        if 'pending_targets' in record:
            label.text+=f"  Targets={len(record['pending_targets'])}"
        route=getattr(manager,'coverage_route',None)
        if route:
            tasks=[t for t in route.tasks.values() if t.get('region')==key]
            label.text+='\nTasks done/pending/return='+str(sum(t['state']=='DONE' for t in tasks))+'/'+str(sum(t['state'] in ('PENDING','FAILED') for t in tasks))+'/'+str(sum(t['state']=='RETURN_PENDING' for t in tasks))
        if record.get('deferred_reason'):
            label.text+='\n'+str(record['deferred_reason'])[:64]

    portals=sorted(topology.portals,key=lambda p:(tuple(sorted(p['rooms'])),tuple(p['cell'])))
    for i,portal in enumerate(portals):
        a,b=portal['rooms'];x,y=map(int,portal['cell'])
        if a not in topology.rooms or b not in topology.rooms or not grid.inside((x,y)):continue
        logical=portal.get('kind')=='logical_distance_boundary';open_=bool(portal.get('traversable'))
        tentative=bool(portal.get('tentative',True))
        ns='portal_blocked' if not open_ else 'portal_logical' if logical else 'portal_measured'
        color=(1.,.15,.1) if not open_ else (.8,.3,1.) if logical else (0.,1.,1.)
        kind=Marker.CUBE if not open_ else Marker.CYLINDER if logical else Marker.SPHERE
        dot=marker(ns,i,kind,color,.5 if tentative else 1.)
        dot.text=portal.get('portal_id','')
        dot.pose.position=point(*grid.world((x,y)),grid.floor+.24)
        dot.scale.x=dot.scale.y=.26;dot.scale.z=.12 if logical else .26
        text=marker('portal_label',i,Marker.TEXT_VIEW_FACING,color)
        text.pose.position=point(*grid.world((x,y)),grid.floor+.44);text.scale.z=.15
        width=portal.get('width_m');width_text=f' {width:.2f}m' if not logical and isinstance(width,(int,float)) else ''
        text.text=portal.get('portal_id','')+f' T{a:04d}<->T{b:04d} '+('logical' if logical else 'neck')+width_text
        text.text+='\n'+('OPEN' if open_ else 'BLOCKED')+(' tentative' if tentative else ' stable')

    route=getattr(manager,'coverage_route',None)
    if route and route.planner is not None:
        debug=marker('global_coverage_route',0,Marker.LINE_STRIP,(1.,.8,.05))
        debug.scale.x=.09
        debug.points=[point(*grid.world(grid.cell(route.pose)),grid.floor+.4)]
        for leg in route.legs:
            portal=next((p for p in topology.portals if p.get('portal_id')==leg['portal']),None)
            if portal:debug.points.append(point(*grid.world(portal['cell']),grid.floor+.4))
        summary=marker('global_coverage_route_text',0,Marker.TEXT_VIEW_FACING,(1.,.8,.05))
        summary.scale.z=.23;summary.pose.position=point(*grid.world(grid.cell(route.pose)),grid.floor+1.)
        summary.text='Route: '+' -> '.join(f'T{k:04d}' for k in route.route)
        summary.text+='\n'+route.reason+' '+str(route.diagnostic()['task_states'])

    # Optional namespace: the bounded map window is distinct from region borders.
    extent=marker('region_map_extent',0,Marker.LINE_STRIP,(.7,.7,.7),.7);extent.scale.x=.06
    lo=grid.origin;hi=lo+grid.size*grid.res
    extent.points=[point(x,y,z) for x,y in ((lo,lo),(hi,lo),(hi,hi),(lo,hi),(lo,lo))]
    return output
