"""Static checks for the CloudFormation access stack, using a dummy account."""
from pathlib import Path
import json,re,yaml

def test_access():
    template=Path(__file__).with_name('access.yaml').read_text()
    acct='123456789012'
    rendered=template.replace('!Sub ','').replace('${AWS::AccountId}',acct).replace('!Ref AWS::AccountId',repr(acct)).replace('!GetAtt Spark.Arn',f'arn:aws:iam::{acct}:role/CreditStressSpark')
    resources=yaml.safe_load(rendered)['Resources']
    user=resources['Runner']
    assert user['Type']=='AWS::IAM::ManagedPolicy'
    assert user['Properties']['Users']==['creditstress-runner']
    policy=user['Properties']['PolicyDocument']
    assert len(json.dumps(policy,separators=(',',':')))<=6144
    # Terraform reads this setting during both creation and destroy refresh.
    assert any(
        statement['Effect'] == 'Allow'
        and 's3:GetAccelerateConfiguration' in statement['Action']
        and 'arn:aws:s3:::creditstress-run-*' in statement['Resource']
        and statement['Condition']['StringEquals']['aws:ResourceAccount'] == acct
        for statement in policy['Statement']
    )
    linked = next(item for item in policy['Statement'] if item['Action']=='iam:CreateServiceLinkedRole')
    service = 'ops.emr-serverless.amazonaws.com'
    assert linked['Condition']['StringEquals']['iam:AWSServiceName'] == service
    assert linked['Resource'] == f'arn:aws:iam::{acct}:role/aws-service-role/{service}/AWSServiceRoleForAmazonEMRServerless*'
    assert any(item['Action']=='glue:DeleteDatabase' and
               item['Resource']==f'arn:aws:glue:us-east-1:{acct}:userDefinedFunction/creditstress_run_*/*'
               for item in policy['Statement'])
    role=resources['Spark']['Properties']
    assert len(json.dumps(role['Policies'],separators=(',',':')))<=10240
    arns=re.findall(r'arn:aws:[^" ]+',json.dumps(resources))
    assert arns
    for arn in arns:
        _,_,service,region,account,path=arn.split(':',5)
        assert service in ('s3','iam','emr-serverless','athena','glue')
        assert region==('' if service in ('s3','iam') else 'us-east-1'),arn
        assert account==('' if service=='s3' else acct),arn
        assert path and (service!='s3' or path.startswith('creditstress-run-')),arn
    print('Access template checks passed:',len(arns),'ARN references')

if __name__=='__main__':
    test_access()
