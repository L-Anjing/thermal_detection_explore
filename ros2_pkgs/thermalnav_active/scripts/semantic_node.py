#!/usr/bin/env python3
"""Optional low-frequency sidecar. Never publishes navigation commands."""
import json
import os
from collections import deque
import base64
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import yaml
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile,DurabilityPolicy,qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image,CameraInfo,PointCloud2
from std_msgs.msg import String
from tf2_ros import Buffer,TransformListener
from cv_bridge import CvBridge
from ament_index_python.packages import get_package_share_directory
from console_events import ConsoleEvents,number,safe_text
from semantic_images import annotate
from semantic_core import MODES
from vlm_client import VLMClient
from spatial_visual import SpatialVisualMemory
from active_node import cloud_points,stamp


def rotation(q):
    x,y,z,w=q.x,q.y,q.z,q.w
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


class SemanticNode(Node):
    def __init__(self):
        super().__init__('thermalnav_semantic')
        config=self.declare_parameter('config_file',get_package_share_directory('thermalnav_active')+'/config/semantic.yaml').value
        with open(config) as f:self.cfg=yaml.safe_load(f)
        self.mode=self.declare_parameter('mode','geometry_only').value
        if self.mode not in MODES:raise ValueError('semantic_mode')
        self.output=Path(self.declare_parameter('capture_dir','log/semantic_keyframes').value)
        self.limit=self.declare_parameter('capture_limit',4).value
        self.candidate_packet=None;self.pending_image=None;self.info=None;self.count=0;self.last_capture=-1e9;self.intent_events=set()
        self.tf=Buffer();self.listener=TransformListener(self.tf,self);self.bridge=CvBridge()
        self.console=ConsoleEvents()
        self.console.emit('SEMANTIC',f"mode={self.mode} 模型={os.getenv('VLM_MODEL',self.cfg.get('model'))} 请求上限={self.cfg.get('max_requests_per_run',2)}；geometry_only仅记录Thermal记忆")
        self.runtime_pub=self.create_publisher(String,'/thermalnav/semantic/runtime',10)
        self.client=VLMClient(self.cfg,event_sink=self.client_event);self.pool=ThreadPoolExecutor(max_workers=1);self.future=None;self.history=[]
        self.memory=SpatialVisualMemory(self.cfg.get('memory_regions',24),self.cfg.get('memory_frames_per_region',3),self.cfg.get('memory_max_age_seconds',180.),self.cfg.get('memory_max_frames',48));self.scans=deque(maxlen=32)
        retained=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.scores=self.create_publisher(String,'/thermalnav/semantic/scores',retained)
        self.create_subscription(String,'/thermalnav/semantic/candidates',self.on_context,retained)
        self.create_subscription(CameraInfo,'/robot0/thermal/left/camera_info',lambda m:setattr(self,'info',m),qos_profile_sensor_data)
        self.create_subscription(Image,'/thermalnav/semantic/keyframe',self.on_image,retained)
        self.create_subscription(PointCloud2,'/cloud_registered',self.scans.append,qos_profile_sensor_data)
        self.create_timer(.2,self.finish)

    def client_event(self,event,f):
        metrics={k:v for k,v in f.items() if k in ('request_id','model','call','budget','reason','validation_reason','inference_seconds','usage')}
        metrics['event']=event
        msg=String();msg.data=json.dumps(metrics);self.runtime_pub.publish(msg)
        request=f.get('request_id','?')
        if event=='request_start':
            self.console.emit('VLM',f"请求 {request} 开始 模型={f['model']} API={f['api_style']} 额度={f['call']}/{f['budget']} 超时={number(f['timeout_seconds'],'s')} 区域={f['regions']}；等待服务返回")
        elif event=='response_valid':
            d=f['result'];tokens=f.get('usage',{}).get('total_tokens','未知')
            if 'selected_region_id' in d:
                detail=f"意图={d.get('intent','SELECT_REGION')} 区域={d['selected_region_id']} 证据={d.get('evidence_type')} confidence={d.get('confidence')} 帧={d.get('evidence_frame_ids',d.get('evidence_refs',[]))} 理由={safe_text(d.get('reason',''))}"
            else:
                detail='区域评分='+str([(r.get('id'),r.get('value'),r.get('uncertain')) for r in d.get('candidates',[])])
            self.console.emit('VLM',f"响应 {request} 校验通过 耗时={number(f['inference_seconds'],'s')} token={tokens} {detail}；是否采用以PLAN/APPLY为准")
            if ('selected_region_id' in d and d['selected_region_id'] is None) or ('candidates' in d and all(r.get('uncertain') for r in d['candidates'])):
                self.console.emit('FALLBACK','模型uncertain / 无可靠区域证据 → 几何策略')
        elif event=='response_error':
            self.console.emit('FALLBACK',f"VLM {request} {f['reason']} 校验原因={f.get('validation_reason')} 耗时={number(f['inference_seconds'],'s')} token={f.get('usage',{}).get('total_tokens','未知')} → 几何策略，无自动重试")
        elif event=='cache_hit':self.console.emit('VLM',f"命中缓存 {request}，未发送新API请求")
        elif event=='skipped':self.console.emit('VLM',f"未发送API 原因={f['reason']} → 几何策略",key=('skip',f['reason']),interval=15.)

    def on_context(self,m):
        try:
            self.candidate_packet=json.loads(m.data)
            if self.pending_image is not None:self.on_image(self.pending_image)
        except (ValueError,TypeError):
            self.candidate_packet=None;self.console.emit('SEMANTIC','候选上下文无效，等待下一次真实规划快照',key='bad_context',interval=15.)

    def on_image(self,m):
        if m.header.frame_id!='robot0/thermal_left_optical' or m.encoding!='mono8':return
        self.pending_image=m
        if self.future or not self.candidate_packet or not self.info:
            self.console.emit('Thermal','等待推理完成/候选上下文/CameraInfo',key='thermal_pending',interval=15.,verbose=True);return
        t=m.header.stamp.sec+m.header.stamp.nanosec*1e-9
        if t-self.last_capture<15. or abs(t-self.candidate_packet['stamp'])>3.:
            self.console.emit('Thermal','关键帧间隔未满足或图像/地图相差超过3秒，跳过',key='thermal_age',interval=15.,verbose=True);return
        if abs(t-self.candidate_packet.get('keyframe_stamp',-1.))>1e-6:return
        if m.header.frame_id!=self.info.header.frame_id or (m.width,m.height)!=(self.info.width,self.info.height):return
        try:
            tf=self.tf.lookup_transform('odom',m.header.frame_id,Time.from_msg(m.header.stamp));q=tf.transform
            origin=np.array([q.translation.x,q.translation.y,q.translation.z]);R=rotation(q.rotation);K=np.array(self.info.k).reshape(3,3)
            thermal_image=self.bridge.imgmsg_to_cv2(m,'bgr8');image,bev,regions=annotate(thermal_image,self.candidate_packet,K,origin,R)
            body=self.tf.lookup_transform('odom','robot0/base',Time.from_msg(m.header.stamp)).transform
            body_rotation=rotation(body.rotation)
            camera=dict(stamp=t,K=K.tolist(),origin=origin.tolist(),rotation=R.tolist(),frame=m.header.frame_id,width=m.width,height=m.height,body_pose=[body.translation.x,body.translation.y,float(np.arctan2(body_rotation[1,0],body_rotation[0,0])),body.translation.z])
            context=dict(self.candidate_packet,regions=regions,image_stamp=t,camera_info=camera,image_modality='thermal_white_hot')
            meta=context['grid'];occ=np.frombuffer(zlib.decompress(base64.b64decode(meta['data'])),np.int8).reshape(meta['size'],meta['size'])
            scan=min(self.scans,key=lambda s:abs(stamp(s)-t),default=None)
            points=cloud_points(scan) if scan is not None and scan.header.frame_id=='odom' else None
            association=self.memory.ingest(thermal_image,context,camera,occ,points,stamp(scan) if scan else None)
            decision=self.memory.decision(context,camera,occ)
            summary=[(r['id'],r['evidence_type'],[e['frame_id'] for e in r.get('evidence',[])]) for r in decision['regions']]
            self.console.emit('Thermal',f"关键帧={association.get('frame_id')} 配对有效={association.get('valid')} 图像/地图差={number(abs(t-context['stamp']),'s')} 区域证据={safe_text(summary,440)}",sim=t)
            self.count+=1;self.last_capture=t;self.pending_image=None
            if self.count<=self.limit:
                folder=self.output/('keyframe_%02d'%self.count);folder.mkdir(parents=True,exist_ok=True)
                cv2.imwrite(str(folder/'thermal.png'),thermal_image);cv2.imwrite(str(folder/'thermal_regions.png'),image);cv2.imwrite(str(folder/'bev.png'),bev)
                (folder/'context.json').write_text(json.dumps(context,ensure_ascii=False));(folder/'association.json').write_text(json.dumps(association))
            if context.get('protocol')=='region_intent_v4':
                memory_packet=dict(status='memory',protocol='region_intent_v4',session_id=context['session_id'],task_id=context['task_id'],image_stamp=t,regions=decision['regions'])
                msg=String();msg.data=json.dumps(memory_packet,ensure_ascii=False);self.scores.publish(msg)
            if self.mode=='semantic_exploration':
                event=context.get('intent_event')
                if not event or event['id'] in self.intent_events:
                    self.console.emit('VLM','无新区域事件或事件已处理，使用几何/现有有效结果',key='same_event',interval=15.,verbose=True);return
                self.intent_events.add(event['id'])
                if len(self.intent_events)>128:self.intent_events={event['id']}
                self.console.emit('DECIDE',f"触发={event.get('reason')} 事件={event['id']} 当前区域={context.get('active_region')} 地图={context['map_version']} 候选={[r['id'] for r in decision['regions']]}",sim=t)
                self.future=self.pool.submit(self.client.select,thermal_image,bev,decision,context,t,intent=True)
        except Exception as e:
            self.console.emit('Thermal','关键帧处理跳过：'+type(e).__name__,key=('thermal_error',type(e).__name__),interval=15.)
            self.get_logger().warning('semantic capture skipped: '+type(e).__name__)

    def finish(self):
        if self.future and self.future.done():
            try:packet=self.future.result()
            except Exception as e:packet=dict(status='error',session_id=self.candidate_packet['session_id'],reason=str(e) if isinstance(e,RuntimeError) else type(e).__name__)
            if packet.get('status')=='ok':self.history=(self.history+[packet['result'].get('scene_summary',packet['result'].get('reason',''))])[-4:]
            if packet.get('status')=='error':self.console.emit('SEMANTIC',f"发布失败结果：{packet.get('reason')} → 几何回退",key=('failure',packet.get('reason')),interval=15.)
            else:self.console.emit('SEMANTIC','已发布校验结果；等待下一次实际规划决定是否采用')
            self.future=None;m=String();m.data=json.dumps(packet,ensure_ascii=False);self.scores.publish(m)


def main():
    rclpy.init();node=SemanticNode()
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:node.pool.shutdown(wait=True,cancel_futures=True);node.destroy_node()
    if rclpy.ok():rclpy.shutdown()


if __name__=='__main__':main()
