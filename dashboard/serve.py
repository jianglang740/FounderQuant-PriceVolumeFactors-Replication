#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本地预览因子看板。

用法：
    python dashboard/serve.py            # http://127.0.0.1:8000/
    python dashboard/serve.py --port 9000
"""
import argparse
import functools
import http.server
import os


def main():
    root = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description='因子看板本地预览')
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--bind', default='127.0.0.1')
    args = ap.parse_args()

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=root)
    with http.server.ThreadingHTTPServer((args.bind, args.port), handler) as httpd:
        print(f'因子看板: http://{args.bind}:{args.port}/  (Ctrl+C 停止)')
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print('\n已停止')


if __name__ == '__main__':
    main()
