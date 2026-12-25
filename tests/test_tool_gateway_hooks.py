# SPDX-License-Identifier: Apache-2.0
import unittest,types,json,tempfile,pathlib
from test_tool_protocol import BODY,CALL
import gateway
from tool_gateway_hooks import install
class Backend:
    tok=types.SimpleNamespace(encode=lambda p,add_special_tokens=False:types.SimpleNamespace(ids=list(range(len(p)//4))))
    def _request(self,cmd,timeout):return [1,2,3],{'finish':'stop','prompt_ms':1,'decode_ms':1}
    def _decode(self,ids):return CALL
class Tests(unittest.TestCase):
 def test_mock_engine_flow(self):
    original=(gateway.parse_request,gateway._run_native,gateway.build_response,gateway._stream_events)
    try:
      install(gateway,Backend(),context=32768,model_id='wemm-video-35b-a3b',stop_ids=set(),done_stats=lambda x:x)
      parsed=gateway.parse_request({**BODY,'model':'wemm-video-35b-a3b','max_output_tokens':128,'stream':True});self.assertIn('KEEP SYSTEM',parsed['_tool_prompt']);self.assertIn('KEEP DEVELOPER',parsed['_tool_prompt']);self.assertNotIn('KEEP SYSTEM',parsed['prompt'])
      output=gateway._run_native(parsed,pathlib.Path('.')); r=gateway.build_response('resp_mock',parsed,output,'test',0);self.assertEqual(r['output'][0]['type'],'function_call');self.assertEqual(json.loads(r['output'][0]['arguments']),{'city':'SyntheticTown','days':2}); events=b''.join(gateway._stream_events(r,r,r['output'][0]['id']));self.assertIn(b'response.function_call_arguments.done',events);self.assertIn(b'response.completed',events)
    finally:gateway.parse_request,gateway._run_native,gateway.build_response,gateway._stream_events=original
if __name__=='__main__':unittest.main(verbosity=2)
