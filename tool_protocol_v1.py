# SPDX-License-Identifier: Apache-2.0
"""Isolated Responses function-call protocol prototype for the official WeMM template.
No tool execution, network connections, or production gateway modifications.
"""
from __future__ import annotations
import json, re, uuid, pathlib
from typing import Any
from jinja2.sandbox import SandboxedEnvironment
from jsonschema import Draft202012Validator
from referencing import Registry

class ProtocolError(ValueError): pass
NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_.:-]{0,127}$")
CALL = re.compile(r"<tool_call>\s*<function=([^>]+)>\s*(.*?)\s*</function>\s*</tool_call>", re.S)
PARAM = re.compile(r"<parameter=([^>]+)>\n?(.*?)\n?</parameter>\s*", re.S)
CONTROL = re.compile(r"<\|(?:im_start|im_end|endoftext|vision_start|vision_end|image_pad|audio_pad|video_pad)\|>|</?(?:tool_call|tool_response|function|parameter)(?:[=>]|\b)", re.I)


def clean_content(value: Any) -> str:
    if not isinstance(value, str): raise ProtocolError('Expected text-only content in tool protocol prototype')
    # Avoid injecting model serialization boundaries from untrusted tool result/arguments.
    return CONTROL.sub(lambda m: m.group(0).replace('<','＜').replace('>','＞'), value)

def no_external_refs(schema):
    if isinstance(schema, dict):
        for k,v in schema.items():
            if k in ('$ref','$dynamicRef','$recursiveRef') and (not isinstance(v,str) or not v.startswith('#')):
                raise ProtocolError('External schema references are not allowed')
            no_external_refs(v)
    elif isinstance(schema, list):
        for item in schema: no_external_refs(item)

def schema_check(schema):
    no_external_refs(schema)
    try: Draft202012Validator.check_schema(schema)
    except Exception as exc: raise ProtocolError('Invalid tool JSON schema') from exc

def validated_args(args,schema):
    if not isinstance(args,dict): raise ProtocolError('Tool arguments must be a JSON object')
    try: Draft202012Validator(schema, registry=Registry()).validate(args)
    except Exception as exc: raise ProtocolError('Generated function arguments failed declared schema') from exc
    return args

def tools_to_template(tools):
    if not isinstance(tools,list): raise ProtocolError('tools must be a list')
    out=[]; schemas={}
    for tool in tools:
        if not isinstance(tool,dict) or tool.get('type')!='function':
            raise ProtocolError('Unsupported non-function tool type; no silent omission')
        fn=tool.get('function',tool)
        name=fn.get('name')
        if not isinstance(name,str) or not NAME.fullmatch(name) or name in schemas: raise ProtocolError('Invalid or duplicate tool name')
        schema=fn.get('parameters',{'type':'object','properties':{},'additionalProperties':False})
        if not isinstance(schema,dict): raise ProtocolError('Function parameter schema must be an object')
        schema_check(schema);schemas[name]=schema
        out.append({'type':'function','function':{'name':name,'description':str(fn.get('description','')),'parameters':schema}})
    return out,schemas

def text_parts(value):
    if isinstance(value,str):return clean_content(value)
    if not isinstance(value,list):raise ProtocolError('Invalid message content')
    parts=[]
    for p in value:
        if isinstance(p,str):parts.append(clean_content(p));continue
        if not isinstance(p,dict) or p.get('type') not in ('input_text','output_text','text','summary_text'):
            raise ProtocolError('Prototype only supports text/tool history; media and opaque reasoning are not discarded')
        parts.append(clean_content(p.get('text','')))
    return '\n'.join(parts)

def prepare(body):
    if body.get('previous_response_id'):raise ProtocolError('Stateful previous_response_id not implemented; provide complete history')
    supplied=body.get('tools',[]); tools,schemas=tools_to_template(supplied)
    choice=body.get('tool_choice','auto'); required_name=None
    if isinstance(choice,dict):
        if choice.get('type')!='function':raise ProtocolError('Unsupported tool_choice type')
        required_name=choice.get('name') or choice.get('function',{}).get('name')
        if required_name not in schemas:raise ProtocolError('Chosen function not in supplied tool list')
        choice='required'
    if choice not in ('auto','none','required'):raise ProtocolError('Unsupported tool_choice')
    if choice=='required' and not schemas:raise ProtocolError('Required tool call without tools')
    if required_name: tools=[t for t in tools if t['function']['name']==required_name]
    if choice=='none': tools=[]
    msgs=[]; system=[]; seen_non_system=False; active_calls={}; seen_outputs=set(); latest_user=False
    if body.get('instructions'):system.append(clean_content(body['instructions']))
    items=body.get('input')
    if isinstance(items,str):items=[{'role':'user','content':items}]
    if not isinstance(items,list):raise ProtocolError('input must be list or text')
    for event in items:
        if isinstance(event,str):event={'role':'user','content':event}
        if not isinstance(event,dict):raise ProtocolError('Invalid input event')
        typ=event.get('type','message'); role=event.get('role')
        if typ=='function_call':
            seen_non_system=True; cid=event.get('call_id'); name=event.get('name')
            if not isinstance(cid,str) or not cid or cid in active_calls or name not in schemas:raise ProtocolError('Unknown/duplicate historical function call')
            try:args=json.loads(event.get('arguments','{}'))
            except Exception as exc:raise ProtocolError('Invalid historical function arguments') from exc
            validated_args(args,schemas[name]);active_calls[cid]=name
            # Serialize values via JSON for structured data, preserve text while preventing prompt delimiter injection.
            safe_args={k:clean_content(v) if isinstance(v,str) else v for k,v in args.items()}
            call={'type':'function','function':{'name':name,'arguments':safe_args}}
            if msgs and msgs[-1].get('role')=='assistant' and 'tool_calls' in msgs[-1]:msgs[-1]['tool_calls'].append(call)
            else:msgs.append({'role':'assistant','content':'','tool_calls':[call]})
        elif typ=='function_call_output':
            seen_non_system=True;cid=event.get('call_id')
            if cid not in active_calls or cid in seen_outputs:raise ProtocolError('Tool result does not match an outstanding call')
            seen_outputs.add(cid); value=event.get('output','')
            msgs.append({'role':'tool','content':text_parts(value)})
        elif typ=='message' or role is not None:
            if role in ('system','developer'):
                if seen_non_system:raise ProtocolError('Mid-history system/developer role not implemented; cannot reorder silently')
                system.append(text_parts(event.get('content','')))
            elif role in ('user','assistant'):
                seen_non_system=True; latest_user|=role=='user';msgs.append({'role':role,'content':text_parts(event.get('content',''))})
            else:raise ProtocolError('Unsupported message role')
        else:raise ProtocolError('Unsupported Responses item type; no silent omission')
    if not latest_user:raise ProtocolError('At least one user query required')
    if set(active_calls)!=seen_outputs:raise ProtocolError('Outstanding historical tool calls need matching results')
    if choice=='required':system.append('The current request requires a valid function call using the supplied tool definition.')
    if system:msgs.insert(0,{'role':'system','content':'\n\n'.join(system)})
    env=SandboxedEnvironment(autoescape=False,trim_blocks=True,lstrip_blocks=True)
    def raise_exc(msg):raise ProtocolError(msg)
    env.globals['raise_exception']=raise_exc
    template=env.from_string(pathlib.Path(__file__).with_name('official_chat_template.jinja').read_text(encoding='utf-8'))
    prompt=template.render(messages=msgs,tools=tools,add_generation_prompt=True,enable_thinking=False,add_vision_id=False)
    return prompt,schemas,choice,required_name

def parse_value(raw, expected):
    # The template writes plain text for string params and JSON for object/list values.
    raw=raw.rstrip('\r\n')
    if expected.get('type')=='string':return raw
    try:return json.loads(raw)
    except Exception:
        if expected.get('type') in (None,'string') or 'oneOf' in expected or 'anyOf' in expected:return raw
        raise ProtocolError('Non-string parameter is not valid JSON')

def parse_completion(text,schemas,choice='auto',required_name=None,complete=True):
    if not complete and '<tool_call>' in text:raise ProtocolError('Truncated tool call cannot be executed')
    if '<tool_call>' not in text:
        if '</tool_call>' in text or choice=='required':raise ProtocolError('Required or malformed tool call not completed')
        return [{'id':'msg_'+uuid.uuid4().hex,'type':'message','role':'assistant','status':'completed','content':[{'type':'output_text','text':text,'annotations':[]}]}]
    if choice=='none':raise ProtocolError('Function calls forbidden by tool_choice')
    first=text.index('<tool_call>'); payload=text[first:]
    if CONTROL.search(text[:first]):raise ProtocolError('Unexpected serialization tag before call')
    result=[]; pos=0
    while pos<len(payload):
        m=CALL.match(payload,pos)
        if not m:raise ProtocolError('Malformed tool call or unexpected suffix')
        name,params=m.groups()
        if name not in schemas or (required_name and name!=required_name):raise ProtocolError('Function not authorized by supplied schema')
        schema=schemas[name]; props=schema.get('properties',{}); args={}; p=0
        while p<len(params):
            match=PARAM.match(params,p)
            if not match:raise ProtocolError('Malformed function argument')
            arg,raw=match.groups()
            if arg in args or not NAME.fullmatch(arg):raise ProtocolError('Duplicate/invalid parameter name')
            if CONTROL.search(raw):raise ProtocolError('Unexpected protocol delimiter inside function argument')
            args[arg]=parse_value(raw,props.get(arg,{}));p=match.end()
        validated_args(args,schema)
        result.append({'id':'fc_'+uuid.uuid4().hex,'type':'function_call','call_id':'call_'+uuid.uuid4().hex,'name':name,'arguments':json.dumps(args,ensure_ascii=False,separators=(',',':')),'status':'completed'})
        pos=m.end()
        while pos<len(payload) and payload[pos].isspace():pos+=1
    return result

def make_response(model,output):
    return {'id':'resp_'+uuid.uuid4().hex,'object':'response','created_at':0,'status':'completed','model':model,'output':output,'usage':None}

def sse_events(response):
    seq=0; events=[]
    def ev(kind,**fields):
        nonlocal seq
        events.append({'type':kind,'sequence_number':seq,**fields});seq+=1
    initial={**response,'status':'in_progress','output':[]}
    ev('response.created',response=initial);ev('response.in_progress',response=initial)
    for i,item in enumerate(response['output']):
        if item['type']=='function_call':
            ev('response.output_item.added',output_index=i,item={**item,'arguments':'','status':'in_progress'})
            ev('response.function_call_arguments.delta',item_id=item['id'],output_index=i,delta=item['arguments'])
            ev('response.function_call_arguments.done',item_id=item['id'],output_index=i,arguments=item['arguments'])
        else:
            ev('response.output_item.added',output_index=i,item={**item,'content':[],'status':'in_progress'})
            part=item['content'][0];blank={**part,'text':''}
            ev('response.content_part.added',item_id=item['id'],output_index=i,content_index=0,part=blank)
            ev('response.output_text.delta',item_id=item['id'],output_index=i,content_index=0,delta=part['text'])
            ev('response.output_text.done',item_id=item['id'],output_index=i,content_index=0,text=part['text'])
            ev('response.content_part.done',item_id=item['id'],output_index=i,content_index=0,part=part)
        ev('response.output_item.done',output_index=i,item=item)
    ev('response.completed',response=response)
    return events
