"""Serve immutable experiment metrics and cheap live health checks without loading models."""
import argparse
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from rag_data.monitoring import render,probe


def main(host='127.0.0.1',port=9108):
    summary=json.loads((ROOT/'reports/phase8_v2_summary.json').read_bytes())
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in ('/metrics','/health'):
                self.send_error(404)
                return
            body=render(summary,probe()).encode() if self.path=='/metrics' else b'ok\n'
            self.send_response(200)
            self.send_header('Content-Type','text/plain; version=0.0.4; charset=utf-8')
            self.send_header('Content-Length',str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def log_message(self,*args):
            pass
    ThreadingHTTPServer((host,port),Handler).serve_forever()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--host',default='127.0.0.1')
    parser.add_argument('--port',type=int,default=9108)
    args=parser.parse_args()
    main(args.host,args.port)
