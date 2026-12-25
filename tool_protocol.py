# SPDX-License-Identifier: Apache-2.0
"""Expanded isolated WeMM Responses adapter. Never executes tools itself.
Uses a pinned official WeMM chat template and a strictly validated XML wire adapter.
"""
from __future__ import annotations
import json,re,uuid,pathlib
from jinja2.sandbox import SandboxedEnvironment
from jsonschema import Draft202012Validator
from referencing import Registry
from tool_protocol_v1 import ProtocolError,NAME,CALL,PARAM,CONTROL,clean_content,schema_check,validated_args,parse_value,make_response

class ToolSpecs(dict):
    def __init__(self):super().__init__();self.kinds={};self.original={};self.unavailable=[];self.alias_by_key={}

def compile_tools(raw,schemas=None):
    if not isinstance(raw,list):raise ProtocolError('tools must be a list')
    schemas=ToolSpecs() if schemas is None else schemas; rendered=[]
    from copy import deepcopy
    def add(t,namespace=None):
      if not isinstance(t,dict):raise ProtocolError('Invalid tool definition')
      typ=t.get('type');fn=t.get('function',t);n=fn.get('name')
      if typ=='namespace':
        if not isinstance(n,str) or not NAME.fullmatch(n) or not isinstance(t.get('tools'),list):raise ProtocolError('Invalid namespace')
        for entry in t['tools']:add(entry,n)
        return
      if typ=='web_search':
        # Provider-server operation; no external network or new permission. Its full definition is retained explicitly.
        schemas.unavailable.append({'type':typ,'definition':deepcopy(t),'reason':'server-side search unavailable in this local adapter'})
        return
      if typ=='tool_search':
        if t.get('execution')!='client':
          schemas.unavailable.append({'type':typ,'definition':deepcopy(t),'reason':'only Codex client execution is supported'});return
        n='__codex_tool_search';desc=t.get('description','');params=t.get('parameters',{'type':'object','properties':{'query':{'type':'string'},'limit':{'type':'integer'}},'required':['query'],'additionalProperties':False})
      elif typ=='custom':
        if not isinstance(n,str) or not NAME.fullmatch(n):raise ProtocolError('Invalid custom tool name')
        fmt=t.get('format') or {'type':'text'}
        if not isinstance(fmt,dict):raise ProtocolError('Invalid custom tool format')
        # Grammar remains visible; Codex actual handler owns grammar/permission validation. No arbitrary execution here.
        desc=str(fn.get('description',''))+'\nFreeform tool input format: '+json.dumps(fmt,ensure_ascii=False)+'\nPlace the entire raw input (not JSON wrapping) in parameter input.'
        params={'type':'object','properties':{'input':{'type':'string','minLength':1,'maxLength':65536}},'required':['input'],'additionalProperties':False}
      elif typ=='function':
        if not isinstance(n,str) or not NAME.fullmatch(n):raise ProtocolError('Invalid function name')
        desc=fn.get('description','');params=fn.get('parameters',{'type':'object','properties':{},'additionalProperties':False})
      else:raise ProtocolError('Unknown tool type; cannot silently omit')
      if not isinstance(params,dict):raise ProtocolError('Invalid function schema')
      schema_check(params)
      alias=(namespace+'.' if namespace else '')+n
      if len(alias)>256 or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_.:-]{0,255}',alias):raise ProtocolError('Invalid combined tool alias')
      key=(typ,namespace,n)
      if key in schemas.alias_by_key:
          existing=schemas.alias_by_key[key]
          if schemas[existing]!=params:raise ProtocolError('Conflicting duplicate tool schema')
          return
      if alias in schemas:raise ProtocolError('Ambiguous tool alias')
      schemas[alias]=params;schemas.kinds[alias]={'kind':typ,'name':n,'namespace':namespace,'format':t.get('format'),'execution':t.get('execution')};schemas.original[alias]=deepcopy(t);schemas.alias_by_key[key]=alias
      rendered.append({'type':'function','function':{'name':alias,'description':str(desc),'parameters':params}})
    for t in raw:add(t)
    return rendered,schemas

def content_parts(value,images,allow_images=True):
    if isinstance(value,str):return clean_content(value)
    if not isinstance(value,list):raise ProtocolError('Invalid message content')
    out=[]
    for p in value:
      if isinstance(p,str):out.append({'type':'text','text':clean_content(p)});continue
      if not isinstance(p,dict):raise ProtocolError('Invalid content part')
      typ=p.get('type')
      if typ in ('input_text','output_text','text','summary_text','reasoning_text'):
        out.append({'type':'text','text':clean_content(p.get('text',''))})
      elif typ=='input_image' and allow_images:
        if not isinstance(p.get('image_url'),str) or not p['image_url'].startswith('data:image/'):
          raise ProtocolError('Only authorized inline image data is supported; no remote URL or file fetch')
        if len(images)>=1:raise ProtocolError('Current Strata image encoder supports one image; no image silently discarded')
        images.append(p);out.append({'type':'image'})
      else:raise ProtocolError('Unsupported content part (no silent omission)')
    return out

def text_only(value,images):
    result=content_parts(value,images,allow_images=False)
    return result if isinstance(result,str) else '\n'.join(x['text'] for x in result)

def make_prompt(body,images=None):
    if body.get('previous_response_id'):raise ProtocolError('Stateless adapter requires full input history')
    images=[] if images is None else images
    rendered,schemas=compile_tools(body.get('tools',[]));choice=body.get('tool_choice','auto');required_name=None
    if isinstance(choice,dict):
      if choice.get('type')!='function':raise ProtocolError('Unsupported tool_choice')
      required_name=choice.get('name') or choice.get('function',{}).get('name')
      if required_name not in schemas:raise ProtocolError('Chosen function unavailable')
      choice='required'
    if choice not in ('auto','none','required'):raise ProtocolError('Unsupported tool_choice')
    if choice=='required' and not schemas:raise ProtocolError('No executable tools for required choice')
    system=[];msgs=[];seen=False;has_user=False;calls={};outputs=set();pending_reasoning=[]
    if body.get('instructions'):system.append(clean_content(body['instructions']))
    items=body.get('input');items=[{'role':'user','content':items}] if isinstance(items,str) else items
    if not isinstance(items,list):raise ProtocolError('Invalid input')
    def alias_for(typ,item):
      ns=item.get('namespace');n=item.get('name') if typ!='tool_search' else '__codex_tool_search'
      alias=schemas.alias_by_key.get((typ,ns,n))
      if alias is None:raise ProtocolError('Historical call refers to unavailable tool schema')
      return alias
    def record_call(typ,item):
      cid=item.get('call_id');alias=alias_for(typ,item)
      if not isinstance(cid,str) or not cid or cid in calls:raise ProtocolError('Invalid or duplicate call id')
      if typ=='function':
        try:args=json.loads(item.get('arguments','{}'))
        except Exception as e:raise ProtocolError('Malformed historical function arguments') from e
      elif typ=='custom':args={'input':item.get('input')}
      else:args=item.get('arguments')
      validated_args(args,schemas[alias]);calls[cid]=(typ,alias)
      safe={k:clean_content(v) if isinstance(v,str) else v for k,v in args.items()}
      entry={'type':'function','function':{'name':alias,'arguments':safe}}
      if msgs and msgs[-1].get('role')=='assistant' and 'tool_calls' in msgs[-1]:msgs[-1]['tool_calls'].append(entry)
      else:msgs.append({'role':'assistant','content':'','tool_calls':[entry]})
    for event in items:
      if isinstance(event,str):event={'role':'user','content':event}
      if not isinstance(event,dict):raise ProtocolError('Invalid input event')
      typ=event.get('type','message');role=event.get('role')
      if typ in ('function_call','custom_tool_call','tool_search_call'):
        seen=True;record_call({'function_call':'function','custom_tool_call':'custom','tool_search_call':'tool_search'}[typ],event)
      elif typ in ('function_call_output','custom_tool_call_output','tool_search_output'):
        seen=True;cid=event.get('call_id');kind={'function_call_output':'function','custom_tool_call_output':'custom','tool_search_output':'tool_search'}[typ]
        if cid not in calls or calls[cid][0]!=kind or cid in outputs:raise ProtocolError('Tool result does not match historical call id/type')
        outputs.add(cid)
        if kind=='tool_search':
          dynamic=event.get('tools',[]); added,_=compile_tools(dynamic,schemas);rendered.extend(added)
          result='Codex tool search result: '+json.dumps(dynamic,ensure_ascii=False)
          msgs.append({'role':'tool','content':clean_content(result)})
        else:msgs.append({'role':'tool','content':content_parts(event.get('output',''),images)})
      elif typ=='reasoning':
        # Local model never relies on encrypted opaque provider reasoning. Preserve visible summaries without exposing opaque blobs.
        if event.get('encrypted_content'):raise ProtocolError('Opaque encrypted reasoning cannot be interpreted by local model; no silent omission')
        summary=event.get('summary') or []
        if summary:pending_reasoning.append(text_only(summary,images))
      elif typ=='message' or role is not None:
        if role in ('system','developer'):
          content=text_only(event.get('content',''),images)
          if seen:msgs.append({'role':'system','content':content})
          else:system.append(content)
        elif role in ('user','assistant'):
          seen=True;has_user|=role=='user';entry={'role':role,'content':content_parts(event.get('content',''),images)}
          if role=='assistant' and pending_reasoning:entry['reasoning_content']='\n'.join(pending_reasoning);pending_reasoning.clear()
          msgs.append(entry)
        else:raise ProtocolError('Unknown message role')
      else:raise ProtocolError('Unsupported Responses history item (no silent omission)')
    if pending_reasoning:raise ProtocolError('Unpaired visible reasoning item')
    if not has_user:raise ProtocolError('No user query')
    if set(calls)!=outputs:raise ProtocolError('Outstanding historical tool call')
    if schemas.unavailable:system.append('The following provider-server tools were requested but are NOT executable on this local adapter. Do not fabricate results or call them. Their complete definitions are retained for transparency:\n'+json.dumps(schemas.unavailable,ensure_ascii=False))
    if choice=='required':system.append('A valid tool call using the advertised function format is required.')
    if system:msgs.insert(0,{'role':'system','content':'\n\n'.join(system)})
    if required_name:rendered=[r for r in rendered if r['function']['name']==required_name]
    if choice=='none':rendered=[]
    env=SandboxedEnvironment(autoescape=False,trim_blocks=True,lstrip_blocks=True)
    def raise_exc(s):raise ProtocolError(s)
    env.globals['raise_exception']=raise_exc
    source=pathlib.Path(__file__).with_name('official_chat_template.jinja').read_text(encoding='utf-8')
    exact="{{- raise_exception('System message must be at the beginning.') }}"
    if source.count(exact)!=1:raise ProtocolError('Unexpected upstream template revision')
    # Narrow, explicit extension: preserve mid-history developer/system messages as ChatML system roles, never downgrade to a user message.
    source=source.replace(exact,"{{- '<|im_start|>system\\n' + content + '<|im_end|>\\n' }}")
    return env.from_string(source).render(messages=msgs,tools=rendered,add_generation_prompt=True,enable_thinking=False,add_vision_id=False),schemas,choice,required_name

def parse_completion(text,schemas,choice='auto',required_name=None,complete=True):
    if '<tool_call>' not in text:
      if '</tool_call>' in text or choice=='required':raise ProtocolError('Required or malformed tool call')
      return [{'id':'msg_'+uuid.uuid4().hex,'type':'message','role':'assistant','status':'completed' if complete else 'incomplete','content':[{'type':'output_text','text':text,'annotations':[]}]}]
    if not complete or choice=='none':raise ProtocolError('Incomplete/disallowed tool call')
    pos=text.index('<tool_call>');prefix=text[:pos];payload=text[pos:];pos=0;out=[]
    if CONTROL.search(prefix):raise ProtocolError('Unexpected serialization delimiter before tool call')
    while pos<len(payload):
      m=CALL.match(payload,pos)
      if not m:raise ProtocolError('Malformed call or trailing suffix')
      alias,params=m.groups();schema=schemas.get(alias)
      if schema is None or (required_name and alias!=required_name):raise ProtocolError('Tool not authorized by request')
      meta=schemas.kinds[alias];props=schema.get('properties',{});args={};p=0
      while p<len(params):
        pm=PARAM.match(params,p)
        if not pm:raise ProtocolError('Malformed argument')
        name,raw=pm.groups()
        if name in args or not NAME.fullmatch(name) or CONTROL.search(raw):raise ProtocolError('Duplicate/invalid argument or embedded protocol marker')
        args[name]=parse_value(raw,props.get(name,{}));p=pm.end()
      validated_args(args,schema)
      item={'id':'fc_'+uuid.uuid4().hex,'call_id':'call_'+uuid.uuid4().hex,'status':'completed'}
      if meta['kind']=='function':item.update(type='function_call',name=meta['name'],arguments=json.dumps(args,ensure_ascii=False,separators=(',',':')))
      elif meta['kind']=='custom':item.update(type='custom_tool_call',name=meta['name'],input=args['input'])
      else:item.update(type='tool_search_call',execution='client',arguments=args)
      if meta['namespace']:item['namespace']=meta['namespace']
      out.append(item);pos=m.end()
      while pos<len(payload) and payload[pos].isspace():pos+=1
    return out

def sse_events(response):
    seq=0;events=[]
    def ev(t,**kw):
      nonlocal seq
      events.append({'type':t,'sequence_number':seq,**kw});seq+=1
    initial={**response,'status':'in_progress','output':[],'usage':None};ev('response.created',response=initial);ev('response.in_progress',response=initial)
    for i,item in enumerate(response['output']):
      typ=item['type'];base_args={'item_id':item['id'],'output_index':i}
      if typ=='function_call':
        ev('response.output_item.added',output_index=i,item={**item,'arguments':'','status':'in_progress'});ev('response.function_call_arguments.delta',**base_args,delta=item['arguments']);ev('response.function_call_arguments.done',**base_args,arguments=item['arguments'])
      elif typ=='custom_tool_call':
        ev('response.output_item.added',output_index=i,item={**item,'input':'','status':'in_progress'});ev('response.custom_tool_call_input.delta',**base_args,delta=item['input']);ev('response.custom_tool_call_input.done',**base_args,input=item['input'])
      elif typ=='tool_search_call':
        ev('response.output_item.added',output_index=i,item={**item,'status':'in_progress'});
      else:
        part=item['content'][0];ev('response.output_item.added',output_index=i,item={**item,'content':[],'status':'in_progress'});ev('response.content_part.added',**base_args,content_index=0,part={**part,'text':''});ev('response.output_text.delta',**base_args,content_index=0,delta=part['text']);ev('response.output_text.done',**base_args,content_index=0,text=part['text']);ev('response.content_part.done',**base_args,content_index=0,part=part)
      ev('response.output_item.done',output_index=i,item=item)
    ev('response.incomplete' if response['status']=='incomplete' else 'response.completed',response=response)
    return events
