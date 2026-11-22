"""Native thermal world and read-only evaluation sensors; chassis-independent."""
import os
import yaml
import xml.etree.ElementTree as ET

def thermal_world(text,config):
    """Assign renderer temperatures only; no semantic output to navigation."""
    with open(config) as f:values=yaml.safe_load(f)
    tree=ET.fromstring(text);world=tree.find('world')
    atmosphere=world.find('atmosphere')
    if atmosphere is None:atmosphere=ET.SubElement(world,'atmosphere',type='adiabatic')
    for tag,value in (('temperature',values['ambient_kelvin']),('temperature_gradient',0)):
        element=atmosphere.find(tag)
        if element is None:element=ET.SubElement(atmosphere,tag)
        element.text=str(value)
    for model in world.findall('model'):
        for link in model.findall('.//link'):
            for visual in link.findall('visual'):
                name='/'.join((model.get('name',''),link.get('name',''),visual.get('name',''))).lower()
                temperature=values['ambient_kelvin']
                for profile in values.get('background_surfaces',[]):
                    if any(word.lower() in name for word in profile['match']):
                        temperature=profile['kelvin'];break
                if model.get('name','').startswith('person_'):temperature=values['person_kelvin']
                plugin=next((p for p in visual.findall('plugin') if p.get('name','').endswith('::Thermal')),None)
                if plugin is None:plugin=ET.SubElement(visual,'plugin',filename='ignition-gazebo-thermal-system',name='ignition::gazebo::systems::Thermal')
                # Preserve an explicitly authored native heat-signature texture.
                if plugin.find('heat_signature') is not None:continue
                element=plugin.find('temperature')
                if element is not None and not model.get('name','').startswith('person_'):
                    authored=float(element.text)
                    if abs(authored-values['ambient_kelvin'])>1e-3:temperature=authored
                if element is None:element=ET.SubElement(plugin,'temperature')
                element.text=str(temperature)
    return ET.tostring(tree,encoding='unicode')

def physics_diagnostics(world_text):
    """Optional evaluation sensors/PostUpdate reader; no geometry/control edits."""
    probe=os.environ.get('THERMALNAV_PHYSICS_PROBE','')
    if not probe:return world_text
    root=ET.fromstring(world_text);world=root.find('world')
    ET.SubElement(world,'plugin',filename='ignition-gazebo-contact-system',name='ignition::gazebo::systems::Contact')
    model=world.find("model[@name='robot0']")
    for link in model.findall('link'):
        collisions=link.findall('collision')
        if not collisions:continue
        sensor=ET.SubElement(link,'sensor',name='thermalnav_contact_probe',type='contact')
        ET.SubElement(sensor,'always_on').text='true';ET.SubElement(sensor,'update_rate').text='50'
        contact=ET.SubElement(sensor,'contact')
        for collision in collisions:ET.SubElement(contact,'collision').text=collision.get('name')
    plugin=ET.SubElement(model,'plugin',filename=probe,name='thermalnav::PhysicsProbe')
    ET.SubElement(plugin,'output').text=os.environ['THERMALNAV_PHYSICS_LOG']
    return ET.tostring(root,encoding='unicode')
