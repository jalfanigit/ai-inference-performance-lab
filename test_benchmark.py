import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from benchmark import Sample, percentile, stream_request, summarize

class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200)
        self.send_header("Content-Type","text/event-stream")
        self.end_headers()
        for event in [
            {"content":"Hello","tokens":[1],"stop":False},
            {"content":" world","tokens":[2],"stop":False},
            {"stop":True,"timings":{"predicted_n":2,"prompt_n":3,"prompt_ms":1,
                                    "predicted_ms":2,"predicted_per_second":1000}}
        ]:
            self.wfile.write(("data: "+json.dumps(event)+"\n\n").encode())
            self.wfile.flush()
    def log_message(self,*args):
        pass

class Tests(unittest.TestCase):
    def test_nearest_rank(self):
        self.assertEqual(percentile([4,1,2,3],.5),2)
        self.assertEqual(percentile([4,1,2,3],.99),4)
    def test_invalid_percentile(self):
        with self.assertRaises(ValueError):
            percentile([], .5)
    def test_aggregate_throughput(self):
        s=Sample(0,1,1,2,10,3,1,2,5)
        self.assertEqual(summarize([s,s],2)["aggregate_output_tokens_per_s"],10)
    def test_stream(self):
        with ThreadingHTTPServer(("127.0.0.1",0),Handler) as server:
            thread=threading.Thread(target=server.serve_forever,daemon=True)
            thread.start()
            try:
                endpoint=f"http://127.0.0.1:{server.server_port}"
                result=stream_request(endpoint,"Test",1,1,2)
                self.assertEqual(result.output_tokens,2)
                self.assertEqual(result.input_tokens,3)
                self.assertGreaterEqual(result.latency_ms,result.ttft_ms)
                with self.assertRaises(RuntimeError):
                    stream_request(endpoint,"Test",2,1,3)
            finally:
                server.shutdown()
                thread.join()

if __name__=="__main__":
    unittest.main()
