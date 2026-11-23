import csv
import io
import json
import threading
import unittest
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import numpy as np

from imports import parse_csv, describe, MAX_BYTES
from opssat import FEATURES
from server import TelemetryService, DashboardServer
from research_archive import STUDIES, research


class ImportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = TelemetryService()
        cls.http = DashboardServer(('127.0.0.1', 0), cls.service)
        cls.worker = threading.Thread(target=cls.http.serve_forever, daemon=True)
        cls.worker.start()
        cls.base = f'http://127.0.0.1:{cls.http.server_port}'
        cls.example = cls.service.download({'kind':'import_example'})[1].decode('utf-8-sig')

    @classmethod
    def tearDownClass(cls):
        cls.http.shutdown(); cls.http.server_close(); cls.worker.join(timeout=5)

    def payload(self, **changes):
        return dict(csv=self.example, channel='CADC0872', sampling=1, budget=.05, **changes)

    def post(self, body=None, origin=None):
        headers={'Content-Type':'application/json'}
        if origin: headers['Origin']=origin
        request=Request(self.base+'/api/import',data=json.dumps(body or self.payload()).encode(),headers=headers)
        return urlopen(request, timeout=30)

    def test_real_upload_matches_model_and_exports(self):
        with self.post() as response: result=json.load(response)
        expected=self.service.diagnosis({'id':'13'})
        self.assertAlmostEqual(result['score'],expected['score'],places=5)
        self.assertEqual(result['alert'], expected['alert'])
        self.assertFalse(result['label_available'])
        with urlopen(self.base+'/api/download?kind=import&id='+result['id']) as response:
            rows=list(csv.DictReader(io.StringIO(response.read().decode('utf-8-sig'))))
        self.assertEqual(len(rows),230)
        self.assertAlmostEqual(float(rows[0]['score']),result['score'])
        self.assertEqual(rows[0]['channel'],'CADC0872')

    def test_unknown_and_expired_imports(self):
        with self.assertRaises(ValueError): self.service.download({'kind':'import','id':'../weights.pt'})
        result=self.service.import_csv(self.payload())
        token=result['id']; old=self.service.importer.cache[token]
        self.service.importer.cache[token]=(old[0]-3601,old[1],old[2])
        with self.assertRaises(ValueError): self.service.download({'kind':'import','id':token})

    def test_validation_contract(self):
        for replacement in [None,'timestamp,value\n',self.example.replace('timestamp,value','value,timestamp',1),
                            self.example+'\n', self.example.replace('+00:00',''), self.example.replace('Z',''),
                            'x'*(MAX_BYTES+1)]:
            if replacement == self.example: continue
            with self.subTest(csv=str(replacement)[:25]), self.assertRaises(ValueError):
                parse_csv(replacement,'CADC0872',1,self.service.bundle[1].scales)
        for cadence in [True,0,-1,'bad',float('nan'),86400,.5]:
            with self.subTest(cadence=cadence),self.assertRaises(ValueError):
                parse_csv(self.example,'CADC0872',cadence,self.service.bundle[1].scales)
        with self.assertRaises(ValueError):parse_csv(self.example,'unknown',1,self.service.bundle[1].scales)

    def test_order_duplicates_nonfinite_constant_and_size(self):
        lines=self.example.strip().splitlines()
        for text in ['\n'.join([lines[0],lines[2],lines[1]]+lines[3:]),
                     '\n'.join([lines[0],lines[1],lines[1]]+lines[2:]),
                     self.example.replace(lines[1],lines[1].split(',')[0]+',nan')]:
            with self.assertRaises(ValueError):self.service.import_csv({**self.payload(),'csv':text})
        constant='\n'.join([lines[0]]+[line.split(',')[0]+',0' for line in lines[1:]])
        with self.assertRaises(ValueError):self.service.import_csv({**self.payload(),'csv':constant})
        with self.assertRaises(ValueError):self.service.import_csv({**self.payload(),'csv':'\n'.join(lines[:5])})

    def test_rejected_requests_are_400_or_403(self):
        with self.assertRaises(HTTPError) as context:self.post({'csv':'bad'})
        self.assertEqual(context.exception.code,400)
        with self.assertRaises(HTTPError) as context:self.post(origin='https://foreign.example')
        self.assertEqual(context.exception.code,403)
        with self.assertRaises(HTTPError) as context:
            urlopen(Request(self.base+'/api/import',data=b'{',headers={'Content-Type':'application/json'}))
        self.assertEqual(context.exception.code,400)

    def test_features_preserve_zero_and_gap(self):
        points,cadence=parse_csv(self.example,'CADC0872',1,self.service.bundle[1].scales)
        self.assertTrue(points.value.eq(0).any())
        row=describe(points,cadence)
        for name in FEATURES:self.assertTrue(np.isclose(row[name],self.service.features.loc[13,name],rtol=1e-7,atol=1e-12))

    def test_upload_bounds_and_sampling_gap(self):
        import pandas as pd
        stamps=pd.date_range('2026-01-01',periods=1041,freq='s',tz='UTC')
        text=pd.DataFrame({'timestamp':stamps,'value':np.sin(np.arange(1041))}).to_csv(index=False)
        with self.assertRaises(ValueError):self.service.import_csv({**self.payload(),'csv':text})
        lines=self.example.strip().splitlines()
        text='\n'.join(lines[:21]+lines[61:])
        result=self.service.import_csv({**self.payload(),'csv':text})
        self.assertTrue(any('缺口' in note for note in result['notes']))
        with self.assertRaises(HTTPError) as context:
            urlopen(Request(self.base+'/api/import',data=b' '*1200000,headers={'Content-Type':'application/json'}))
        self.assertEqual(context.exception.code,413)

    def test_supporting_materials_are_public_but_sources_are_not(self):
        for route in ['/workflow.js','/workflow.css','/materials/comparison','/materials/defense']:
            with urlopen(self.base+route) as response:self.assertEqual(response.status,200)
        with self.assertRaises(HTTPError) as context:urlopen(self.base+'/imports.py')
        self.assertEqual(context.exception.code,404)

    def test_archive_matches_saved_rows_and_separates_scope(self):
        for key in STUDIES:
            with urlopen(self.base+'/api/research?study='+key) as response:data=json.load(response)
            self.assertTrue(data['available']);self.assertFalse(data['deployed'])
            self.assertGreater(len(data['rows']),0);self.assertTrue(data['scope'])
        with self.assertRaises(ValueError):research({'study':'../demo_model/weights.pt'})


if __name__=='__main__': unittest.main()
