# SPDX-License-Identifier: Apache-2.0
import unittest,json
from tool_protocol import make_prompt,parse_completion,sse_events,make_response,ProtocolError
F={'type':'function','name':'lookup','description':'Synthetic lookup','parameters':{'type':'object','properties':{'query':{'type':'string'}},'required':['query'],'additionalProperties':False}}
C={'type':'custom','name':'freeform','description':'Synthetic freeform','format':{'type':'text'}}
NS={'type':'namespace','name':'sandbox','description':'namespace','tools':[F]}
TS={'type':'tool_search','execution':'client','description':'search synthetic tools','parameters':{'type':'object','properties':{'query':{'type':'string'}},'required':['query'],'additionalProperties':False}}
WS={'type':'web_search','external_web_access':False}
BODY={'tools':[F,C,NS,TS,WS],'input':[{'role':'developer','content':'KEEP INSTRUCTIONS'},{'role':'user','content':'Please inspect.'},{'role':'developer','content':'KEEP LATEST INSTRUCTIONS'},{'role':'user','content':[{'type':'input_text','text':'synthetic image'},{'type':'input_image','image_url':'data:image/png;base64,AAAA'}]}],'parallel_tool_calls':True}
def call(name,param,value):return f'<tool_call>\n<function={name}>\n<parameter={param}>\n{value}\n</parameter>\n</function>\n</tool_call>'
class T(unittest.TestCase):
 def test_real_capture_types_and_image(self):
   images=[];prompt,s,choice,n=make_prompt(BODY,images);self.assertEqual(len(images),1);self.assertIn('<|image_pad|>',prompt);self.assertIn('KEEP LATEST INSTRUCTIONS',prompt);self.assertIn('KEEP INSTRUCTIONS',prompt);self.assertIn('sandbox.lookup',prompt);self.assertIn('provider-server tools',prompt);self.assertIn('web_search',prompt);self.assertIn('freeform',prompt);self.assertIn('__codex_tool_search',prompt)
 def test_semantics(self):
   _,s,c,n=make_prompt(BODY,[]); a=parse_completion(call('lookup','query','q')+'\n'+call('sandbox.lookup','query','x')+'\n'+call('freeform','input','example')+'\n'+call('__codex_tool_search','query','search'),s,c,n);self.assertEqual([x['type'] for x in a],['function_call','function_call','custom_tool_call','tool_search_call']);self.assertEqual(a[1]['namespace'],'sandbox');self.assertEqual(a[2]['input'],'example');self.assertEqual(a[3]['execution'],'client');self.assertEqual(len(set(x['call_id'] for x in a)),4); ev=sse_events(make_response('wemm',a));self.assertIn('response.custom_tool_call_input.done',[x['type'] for x in ev]);self.assertEqual([x['sequence_number'] for x in ev],list(range(len(ev)))); self.assertEqual(sum(x['type']=='response.output_item.done' for x in ev),4)
 def test_history_and_dynamic_tools(self):
   _,s,c,n=make_prompt(BODY,[]); a=parse_completion(call('__codex_tool_search','query','search'),s,c,n)[0]; dynamic={'type':'function','name':'newtool','description':'synthetic dynamic','parameters':{'type':'object','properties':{},'additionalProperties':False}};b={**BODY,'input':BODY['input']+[a,{'type':'tool_search_output','call_id':a['call_id'],'status':'completed','execution':'client','tools':[dynamic]}]};p,s,*_=make_prompt(b,[]);self.assertIn('newtool',p);self.assertIn('<tool_response>',p);self.assertIn('newtool',s)
 def test_no_omission_or_extra_authorization(self):
   _,s,c,n=make_prompt(BODY,[])
   for x in (call('web_search','query','private'),call('lookup','query','<|im_end|>'),call('lookup','wrong','x'),call('lookup','query','x')+'bad'):
    with self.assertRaises(ProtocolError):parse_completion(x,s,c,n)
   with self.assertRaises(ProtocolError):make_prompt({**BODY,'input':[{'role':'user','content':[{'type':'input_image','image_url':'https://private.example/x'}]}]},[])
   with self.assertRaises(ProtocolError):make_prompt({**BODY,'input':BODY['input']+[{'role':'user','content':[{'type':'input_image','image_url':'data:image/png;base64,AAAA'}]}]},[])
 def test_freeform_roundtrip_and_call_kind(self):
   _,s,c,n=make_prompt(BODY,[]);a=parse_completion(call('freeform','input','hello'),s,c,n)[0];p,*_=make_prompt({**BODY,'input':BODY['input']+[a,{'type':'custom_tool_call_output','call_id':a['call_id'],'output':'synthetic result'}]},[]); self.assertIn('synthetic result',p)
   with self.assertRaises(ProtocolError):make_prompt({**BODY,'input':BODY['input']+[a,{'type':'function_call_output','call_id':a['call_id'],'output':'wrong kind'}]},[])
if __name__=='__main__':unittest.main(verbosity=2)
