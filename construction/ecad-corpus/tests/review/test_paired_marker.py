import json
import tempfile
import unittest
from pathlib import Path

from ecad_corpus.review.decisions import DecisionValidationError
from ecad_corpus.review.server import ReviewServerState, validate_geometry_form_payload
from ecad_corpus.review.session import build_table_session
from ecad_corpus.review.spec import ReviewSpec, ReviewSpecError
if __package__:
    from .test_server import _marker_session
else:
    from test_server import _marker_session


def paired_session(root):
    _marker_session(root)
    path=root/'geometry-spec.json';raw=json.loads(path.read_text())
    raw['annotation']['profile']='paired_point_marker'
    raw['annotation']['points']=[{'key':f'tip{i}_xy','title':f'Tip {i}','status_field':f'status{i}'} for i in (1,2)]
    for i in (1,2):raw['form']['fields'].append({'key':f'status{i}','options':[{'value':v} for v in ['visible','not_visible','unclear']]})
    path.write_text(json.dumps(raw))
    return build_table_session(table_path=root/'geometry.jsonl',spec_path=path,media_roots={'g':root/'geometry-media'})


def payload(status='visible', first=(20,30), second=(70,80)):
    return json.dumps({'schema_version':'geometry-form/v1','fields':{
        'marker_visibility':status,'status1':'visible' if first else 'not_visible','status2':'visible' if second else 'not_visible'},
        'geometry':{'tip1_xy':first,'tip2_xy':second},'notes':'fixture only','context':{'receipt':'fixture'}})


class PairedMarkerTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.session=paired_session(self.root)
    def tearDown(self):self.tmp.cleanup()
    def validate(self,p,label='complete'):
        validate_geometry_form_payload(self.session.spec,self.session.items[0],label,p)
    def test_zero_one_two(self):
        self.validate(payload())
        self.validate(payload(second=None))
        self.validate(payload('not_visible',None,None))
    def test_stale_or_outside_geometry_rejected(self):
        for p in [payload('not_visible'),payload(first=(101,20)),payload('visible',None,None)]:
            with self.assertRaises(DecisionValidationError):self.validate(p)
    def test_third_point_rejected(self):
        p=json.loads(payload());p['geometry']['tip3_xy']=[40,50]
        with self.assertRaises(DecisionValidationError):self.validate(json.dumps(p))
    def test_resume_and_append_revisions(self):
        path=self.root/'decisions';s=ReviewServerState(self.session,path,reviewer_id='test-agent')
        subject=self.session.items[0].subject_id
        first=s.record_decision(subject,'complete',payload())
        reopened=ReviewServerState(self.session,path,reviewer_id='test-agent')
        second=reopened.record_decision(subject,'complete',payload(second=None))
        self.assertEqual(second.revision,first.revision+1)
        self.assertEqual(len((path/'decisions.jsonl').read_text().splitlines()),2)
    def test_profile_requires_two_points(self):
        raw=json.loads((self.root/'geometry-spec.json').read_text());raw['annotation']['points'].pop()
        with self.assertRaises(ReviewSpecError):ReviewSpec.from_mapping(raw)


if __name__=='__main__':unittest.main()
