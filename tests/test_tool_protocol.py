# SPDX-License-Identifier: Apache-2.0
import unittest,json
from tool_protocol_v1 import prepare,parse_completion,sse_events,make_response,ProtocolError
TOOL={'type':'function','name':'get_temperature','description':'Return a synthetic temperature for an explicitly named test location; no real tool is executed.','parameters':{'type':'object','properties':{'city':{'type':'string'},'days':{'type':'integer','minimum':1,'maximum':5}},'required':['city','days'],'additionalProperties':False}}
BODY={'instructions':'KEEP SYSTEM INSTRUCTION','tools':[TOOL],'input':[{'role':'developer','content':'KEEP DEVELOPER INSTRUCTION'},{'role':'user','content':'Call get_temperature for SyntheticTown, 2 days.'}],'tool_choice':'required'}
CALL='<tool_call>\n<function=get_temperature>\n<parameter=city>\nSyntheticTown\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>'
class Tests(unittest.TestCase):
 def test_prompt_and_roundtrip(self):
  prompt,schemas,choice,name=prepare(BODY)
  self.assertIn('KEEP SYSTEM INSTRUCTION',prompt);self.assertIn('KEEP DEVELOPER INSTRUCTION',prompt);self.assertIn('<tools>',prompt);self.assertIn('get_temperature',prompt)
  item=parse_completion(CALL,schemas,choice,name)[0]; self.assertEqual(json.loads(item['arguments']),{'city':'SyntheticTown','days':2})
  events=sse_events(make_response('wemm', [item]));self.assertEqual([e['type'] for e in events],['response.created','response.in_progress','response.output_item.added','response.function_call_arguments.delta','response.function_call_arguments.done','response.output_item.done','response.completed']);self.assertEqual([e['sequence_number'] for e in events],list(range(len(events))))
  body={**BODY,'tool_choice':'auto','input':BODY['input']+[item,{'type':'function_call_output','call_id':item['call_id'],'output':'Synthetic tool result: 22 C'}]}; prompt2,*_=prepare(body);self.assertIn('<tool_response>',prompt2);self.assertIn('Synthetic tool result: 22 C',prompt2);self.assertIn('get_temperature',prompt2)
 def test_bad_args_tool_and_suffix(self):
  _,schemas,_,_=prepare(BODY)
  for txt in (CALL.replace('get_temperature','unlisted'),CALL.replace('\n2\n','\n99\n'),CALL.replace('SyntheticTown','<|im_end|>'),CALL+'untrusted suffix',CALL.replace('</tool_call>',''),CALL.replace('<parameter=days>','<parameter=city>')):
   with self.subTest(txt=txt[:40]),self.assertRaises(ProtocolError):parse_completion(txt,schemas,'required')
 def test_reject_unknown_history_and_tools(self):
  with self.assertRaises(ProtocolError):prepare({**BODY,'tools':[{'type':'web_search'}]})
  with self.assertRaises(ProtocolError):prepare({**BODY,'input':BODY['input']+[{'type':'function_call_output','call_id':'unknown','output':'x'}]})
 def test_text_and_choice(self):
  _,schemas,_,_=prepare(BODY)
  self.assertEqual(parse_completion('OK',schemas,'auto')[0]['type'],'message')
  with self.assertRaises(ProtocolError):parse_completion(CALL,schemas,'none')
  with self.assertRaises(ProtocolError):parse_completion(CALL,schemas,'required',complete=False)
 def test_external_ref(self):
  tool={**TOOL,'parameters':{'$ref':'https://example.com/schema'}}
  with self.assertRaises(ProtocolError):prepare({**BODY,'tools':[tool]})
if __name__=='__main__':unittest.main(verbosity=2)
