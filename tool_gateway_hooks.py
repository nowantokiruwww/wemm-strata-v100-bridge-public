# SPDX-License-Identifier: Apache-2.0
"""Experimental isolated Strata text + function-tool bridge hooks.
Installs into the known gateway module; does not run or execute any tools.
Never deploy over production without separate runtime validation.
"""
import time
from tool_protocol import make_prompt,parse_completion,sse_events,ProtocolError


def install(base, backend, *, context, model_id, stop_ids, done_stats):
    old_parse=base.parse_request; old_run=base._run_native; old_response=base.build_response; old_sse=base._stream_events
    def parse(body):
        if not body.get('tools') and not any(isinstance(x,dict) and x.get('type') in ('function_call','function_call_output','custom_tool_call','custom_tool_call_output','tool_search_call','tool_search_output') for x in (body.get('input') if isinstance(body.get('input'),list) else [])):
            return old_parse(body)
        if body.get('model',model_id) not in (model_id,'wemm','wemm-local/wemm-video-35b-a3b'):
            raise base.APIError(404,'Unknown model','model_not_found')
        try:
            images=[]
            prompt,schemas,choice,required_name=make_prompt(body,images)
            media=[base._extract_image(part) for part in images]
            max_out=int(body.get('max_output_tokens') or 256)
            if max_out<1:raise ProtocolError('max_output_tokens must be positive')
            max_out=min(max_out,base.HARD_MAX_OUTPUT)
        except (ProtocolError,ValueError,TypeError) as e:
            raise base.APIError(400,str(e),'unsupported_tool_protocol','tools') from e
        # Full instructions are in the actual rendered prompt; no raw prompt metadata persists.
        return {'model':model_id,'prompt':'[tool turn: full prompt not persisted in metadata]','system':'','media':{'image':media,'audio':[],'video':[]},'max_output_tokens':max_out,'stream':bool(body.get('stream',False)),'instructions':None,'requested_model':body.get('model',model_id),'_tool_prompt':prompt,'_schemas':schemas,'_choice':choice,'_required_name':required_name,'_tools':body.get('tools',[]),'_parallel':bool(body.get('parallel_tool_calls',True))}
    def run(parsed,run_dir):
        if '_tool_prompt' not in parsed:return old_run(parsed,run_dir)
        started=time.monotonic();ids=backend.tok.encode(parsed['_tool_prompt'],add_special_tokens=False).ids
        max_new=parsed['max_output_tokens']
        if len(ids)+max_new>context:
            raise base.APIError(400,f'full prompt {len(ids)} + generation {max_new} exceeds {context}; no tools or instructions removed','context_exceeded','input')
        if parsed['media']['image']:
            raw,ext=parsed['media']['image'][0]
            sve,n_tokens,vision_seconds=backend._encode_image(raw,ext,run_dir)
            expanded=[]; count=0
            for i,t in enumerate(ids):
                if t==248056 and i>0 and ids[i-1]==248053:
                    expanded.extend([248056]*n_tokens);count+=1
                else: expanded.append(t)
            if count!=1:raise base.APIError(400,'Expected exactly one official inline image placeholder','vision_layout')
            ids=expanded
            if len(ids)+max_new>context:raise base.APIError(400,'Full rendered prompt plus image tokens exceeds configured context; no content dropped','context_exceeded')
            tokens,done=backend._request(f'GENI {max_new} temperature=0 seed=1 {sve} '+','.join(map(str,ids)),timeout=600)
        else:
            tokens,done=backend._request(f'GEN {max_new} temperature=0 seed=1 '+','.join(map(str,ids)),timeout=600)
        stats=done_stats(done); trimmed=[]
        for token in tokens:
            if token in stop_ids:break
            trimmed.append(token)
        txt=backend._decode(trimmed); complete=stats.get('finish')!='length'
        try:
            output=parse_completion(txt,parsed['_schemas'],parsed['_choice'],parsed['_required_name'],complete=complete)
            if not parsed['_parallel'] and len(output)>1:raise ProtocolError('Multiple calls disallowed by request')
        except ProtocolError as exc:raise base.APIError(422,str(exc),'invalid_tool_generation') from exc
        return {'text':txt if output and output[0]['type']=='message' else '', 'generated':tokens,'input_tokens':len(ids),'finish_reason':'eos' if complete else 'length','prefill_seconds':stats.get('prompt_ms',0)/1000,'seconds':(stats.get('prompt_ms',0)+stats.get('decode_ms',0))/1000,'runtime':'Strata isolated tool prototype','native_audio':False,'has_audio':False,'_gateway_elapsed_seconds':time.monotonic()-started,'_tool_output':output}
    def response(response_id,parsed,engine,run_id,created_at,status=None,include_output=True):
        result=old_response(response_id,parsed,engine,run_id,created_at,status=status,include_output=include_output)
        if '_tool_output' in engine and include_output:
            result['output']=engine['_tool_output'];result['tools']=parsed['_tools'];result['tool_choice']=parsed['_choice'];result['output_text']='' if result['output'][0]['type']!='message' else engine['text'];result['parallel_tool_calls']=parsed['_parallel']
        return result
    def stream(final,created,msg_id):
        if final['output'] and final['output'][0]['type']!='message':
            return [base._sse(e['type'],e) for e in sse_events(final)]
        return old_sse(final,created,msg_id)
    base.parse_request=parse;base._run_native=run;base.build_response=response;base._stream_events=stream
