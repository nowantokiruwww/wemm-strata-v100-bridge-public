#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fetch the original public WeMM chat template from a pinned upstream revision.
No weights, credentials, or user data are transferred. This repository does not redistribute the template.
"""
import hashlib,pathlib,urllib.request
REV='39451f402ac8f81db404bcc951ac2b2d25ae8d6a'
SHA='67dd2d0f73feccb4c5aa392b6e462e2b870498d6b98b9d30abc5694402d603ef'
URL=f'https://huggingface.co/tencent/WeMM-Video-35BA3B/raw/{REV}/chat_template.jinja'
path=pathlib.Path(__file__).resolve().parents[1]/'official_chat_template.jinja'
if path.exists():
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:raise SystemExit('Existing template has unexpected checksum; refusing overwrite.')
    print('Pinned template already verified.');raise SystemExit(0)
with urllib.request.urlopen(URL,timeout=30) as response:
    data=response.read(128*1024+1)
if len(data)>128*1024 or hashlib.sha256(data).hexdigest()!=SHA:raise SystemExit('Unexpected upstream content; no file written.')
with path.open('xb') as f:f.write(data)
print('Pinned template verified. Upstream license remains applicable.')
