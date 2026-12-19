#!/usr/bin/env bash
# Collect the AWS facts the report needs (instances, Spark workers, S3 sizes, IAM, network, cost) into ONE
# folder OUTSIDE the repo, so account ids and IPs are never committed.
# Runs on: the EC2 master host (or any machine with the AWS CLI and read access), ~1 min
#   bash scripts/benchmarks/run/aws_evidence.sh
#   OUT=~/aws_evidence START=2026-09-01 END=2026-12-31 bash scripts/benchmarks/run/aws_evidence.sh
# Needs read permissions: ec2:Describe*, s3:ListBucket, iam:Get*/List* on the project role, ce:GetCostAndUsage.
# A missing permission only skips that part (the error is written to the file).
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO"
if [[ -x .venv/bin/python ]]; then PY=.venv/bin/python; else PY=python3; fi
BUCKET_S3A="$($PY -c 'import config; print(config.S3_BUCKET)')"
BUCKET="${BUCKET_S3A#s3a://}"
REGION="${AWS_REGION:-ap-southeast-2}"
OUT="${OUT:-$HOME/aws_evidence}"
START="${START:-2026-09-01}"
END="${END:-$(date +%Y-%m-%d)}"
mkdir -p "$OUT"
echo "writing to $OUT (bucket $BUCKET, region $REGION)"

run() {   # run "<file>" <command...>: save stdout and stderr, never stop the script
  local file="$1"; shift
  { echo "\$ $*"; "$@"; } > "$OUT/$file" 2>&1 || echo "  (failed: see $OUT/$file)"
  echo "  $file"
}

echo "--- EC2 instances (type, state, private IP, AZ, launch time, name tag)"
run ec2_instances.txt aws ec2 describe-instances --region "$REGION" \
  --query 'Reservations[].Instances[].{Id:InstanceId,Type:InstanceType,State:State.Name,PrivateIp:PrivateIpAddress,AZ:Placement.AvailabilityZone,Launch:LaunchTime,Name:Tags[?Key==`Name`]|[0].Value,Role:IamInstanceProfile.Arn,SG:SecurityGroups[].GroupName}' \
  --output table
run ec2_instance_types.txt aws ec2 describe-instance-types --region "$REGION" --instance-types m7i-flex.large \
  --query 'InstanceTypes[].{Type:InstanceType,vCPU:VCpuInfo.DefaultVCpus,MemoryMiB:MemoryInfo.SizeInMiB,Network:NetworkInfo.NetworkPerformance}' \
  --output table
run ec2_volumes.txt aws ec2 describe-volumes --region "$REGION" \
  --query 'Volumes[].{Id:VolumeId,SizeGiB:Size,Type:VolumeType,State:State,Instance:Attachments[0].InstanceId}' --output table

echo "--- security groups (inbound rules)"
run security_groups.txt aws ec2 describe-security-groups --region "$REGION" \
  --query 'SecurityGroups[].{Name:GroupName,Id:GroupId,Inbound:IpPermissions[].{From:FromPort,To:ToPort,Proto:IpProtocol,Cidr:IpRanges[].CidrIp,FromSG:UserIdGroupPairs[].GroupId}}' \
  --output json

echo "--- Spark master: alive workers, cores and memory"
run spark_workers.json curl -s --max-time 5 http://localhost:8080/json/

echo "--- S3: size and object count per prefix"
{
  echo "prefix,objects,bytes,GiB"
  for prefix in $(aws s3api list-objects-v2 --bucket "$BUCKET" --delimiter / --query 'CommonPrefixes[].Prefix' --output text 2>/dev/null); do
    for sub in $(aws s3api list-objects-v2 --bucket "$BUCKET" --prefix "$prefix" --delimiter / --query 'CommonPrefixes[].Prefix' --output text 2>/dev/null) "$prefix"; do
      read -r n bytes < <(aws s3api list-objects-v2 --bucket "$BUCKET" --prefix "$sub" \
          --query '[length(Contents[]), sum(Contents[].Size)]' --output text 2>/dev/null)
      [[ "$n" == "None" || -z "$n" ]] && continue
      echo "$sub,$n,$bytes,$(awk -v b="$bytes" 'BEGIN{printf "%.2f", b/1024/1024/1024}')"
    done
  done
} > "$OUT/s3_prefix_sizes.csv" 2>&1
echo "  s3_prefix_sizes.csv"
run s3_all_objects.txt aws s3 ls "s3://$BUCKET" --recursive --summarize --human-readable
tail -n 2 "$OUT/s3_all_objects.txt" > "$OUT/s3_total_summary.txt" 2>/dev/null
run s3_bucket_settings.txt bash -c "aws s3api get-bucket-location --bucket $BUCKET; \
  aws s3api get-public-access-block --bucket $BUCKET; aws s3api get-bucket-encryption --bucket $BUCKET"

echo "--- IAM role of this instance and its policies"
ROLE="$(curl -s --max-time 2 -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' \
  | xargs -I{} curl -s --max-time 2 -H 'X-aws-ec2-metadata-token: {}' http://169.254.169.254/latest/meta-data/iam/security-credentials/ 2>/dev/null)"
echo "role: ${ROLE:-unknown}" > "$OUT/iam_role.txt"
if [[ -n "$ROLE" ]]; then
  run iam_role_policies.txt bash -c "aws iam list-attached-role-policies --role-name $ROLE; \
    for p in \$(aws iam list-role-policies --role-name $ROLE --query PolicyNames --output text); do \
      aws iam get-role-policy --role-name $ROLE --policy-name \$p; done"
fi

echo "--- cost by service and by usage type ($START .. $END)"
run cost_by_service.json aws ce get-cost-and-usage --region us-east-1 --time-period Start="$START",End="$END" \
  --granularity MONTHLY --metrics UnblendedCost --group-by Type=DIMENSION,Key=SERVICE
run cost_by_usage_type.json aws ce get-cost-and-usage --region us-east-1 --time-period Start="$START",End="$END" \
  --granularity MONTHLY --metrics UnblendedCost UsageQuantity --group-by Type=DIMENSION,Key=USAGE_TYPE

echo "=== done. Open $OUT and copy the numbers into the report (Table 6, Appendix B)."
echo "    Do NOT commit this folder: it holds account-specific ids and IP addresses."
