import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from moxian_web import cart_jobs
from moxian_web.cart_service import CartService, open_loop_reports


def test_batch_uses_available_continuous_windows():
    assert cart_jobs.training_batch(39,64)==(39,39)
    assert cart_jobs.training_batch(130,64)==(64,128)
    assert cart_jobs.training_batch(9000,300)==(300,8100)
    with pytest.raises(ValueError,match='只有 15'):
        cart_jobs.training_batch(15,64)


def test_original_cart_panel_accepts_train_only_and_exposes_reports(tmp_path):
    service=CartService(tmp_path)
    meta=dict(split='train',frames=64,source=dict(hand_side='left'))
    with patch('moxian_web.cart_data.manifest',return_value=(tmp_path,meta)),patch(
            'moxian_web.cart_service.subprocess.Popen',return_value=Mock()) as launch:
        result=service.start_job('train',dict(datasets=['capture'],epochs=2,policy_objective='contact-priority'))
    call=launch.call_args.args[0]
    assert 'moxian_web.cart_cli' in call and call[call.index('--datasets')+1:call.index('--job-id')]==['capture']
    assert call[call.index('--epochs')+1]=='2'
    folder=tmp_path/'models'/result['id']
    folder.mkdir(parents=True)
    (folder/'status.json').write_text(json.dumps(dict(status='finished')))
    payload=dict(update=1,metrics=dict(frames=54,contact_recall=.25))
    (folder/'open_loop_latest.json').write_text(json.dumps(payload))
    assert open_loop_reports(folder)==dict(latest=payload)
    model=service.catalog('models')[0]
    assert model['id']==result['id'] and model['offline_only'] and model['open_loop']['latest']==payload
    service.close()


def test_training_job_prepares_data_and_uses_configured_priority_trainer(tmp_path,monkeypatch):
    model=tmp_path/'models'/'test'
    metadata=dict(split='train')
    prepare=Mock()
    ik=Mock()
    process=Mock(returncode=0)

    def spawn(command,**kwargs):
        assert command[command.index('--objective')+1]=='contact-priority'
        assert command[command.index('--effective-batch')+1]=='39'
        (model/'status.json').write_text(json.dumps(dict(status='finished')))
        process.poll.return_value=0
        return process

    monkeypatch.setattr(cart_jobs.torch,'cuda',SimpleNamespace(is_available=lambda:True,empty_cache=lambda:None))
    monkeypatch.setattr(cart_jobs,'manifest',lambda *_:(tmp_path,metadata))
    monkeypatch.setattr(cart_jobs,'preprocessing_current',lambda *_:False)
    monkeypatch.setattr(cart_jobs,'preprocess',prepare)
    monkeypatch.setattr(cart_jobs,'prepare_ik',ik)
    monkeypatch.setattr(cart_jobs,'load_sessions',lambda *_:([{}],{}))
    monkeypatch.setattr(cart_jobs,'attach_ik',lambda *_:None)
    monkeypatch.setattr(cart_jobs,'windows',lambda *_:[None]*39)
    monkeypatch.setattr(cart_jobs.subprocess,'Popen',spawn)
    assert cart_jobs.train(tmp_path,['capture'],[],'test',epochs=1)==model
    assert json.loads((model/'reference_config.json').read_text())['validation_ids']==[]
    prepare.assert_called_once()
    ik.assert_called_once()
