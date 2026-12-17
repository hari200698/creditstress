resource "aws_s3_bucket" "run" {
  bucket_prefix = "creditstress-run-"
  force_destroy = true
}
resource "aws_s3_bucket_public_access_block" "private" {
  bucket                  = aws_s3_bucket.run.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}
resource "aws_s3_bucket_server_side_encryption_configuration" "aes" {
  bucket = aws_s3_bucket.run.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}
resource "aws_s3_bucket_lifecycle_configuration" "expire" {
  bucket = aws_s3_bucket.run.id
  rule {
    id     = "temporary"
    status = "Enabled"
    filter {}
    expiration { days = 1 }
    abort_incomplete_multipart_upload { days_after_initiation = 1 }
  }
}
resource "aws_emrserverless_application" "spark" {
  name          = aws_s3_bucket.run.id
  release_label = "emr-7.10.0"
  type          = "SPARK"
  maximum_capacity {
    cpu    = "4 vCPU"
    memory = "16 GB"
    disk   = "80 GB"
  }
  auto_start_configuration { enabled = true }
  auto_stop_configuration {
    enabled              = true
    idle_timeout_minutes = 1
  }
}
data "aws_caller_identity" "current" {}
resource "aws_athena_workgroup" "check" {
  name          = aws_s3_bucket.run.id
  force_destroy = true
  configuration {
    enforce_workgroup_configuration = true
    bytes_scanned_cutoff_per_query  = 20000000
    result_configuration {
      output_location = "s3://${aws_s3_bucket.run.id}/athena/"
      encryption_configuration { encryption_option = "SSE_S3" }
    }
  }
}
resource "aws_glue_catalog_database" "results" {
  name = replace(aws_s3_bucket.run.id, "-", "_")
}
resource "aws_glue_catalog_table" "results" {
  database_name = aws_glue_catalog_database.results.name
  name          = "vintage_scores"
  table_type    = "EXTERNAL_TABLE"
  parameters    = { classification = "parquet", EXTERNAL = "TRUE" }
  storage_descriptor {
    location      = "s3://${aws_s3_bucket.run.id}/output/"
    input_format  = "org.apache.hadoop.hive.ql.io.parquet.MapredParquetInputFormat"
    output_format = "org.apache.hadoop.hive.ql.io.parquet.MapredParquetOutputFormat"
    ser_de_info { serialization_library = "org.apache.hadoop.hive.ql.io.parquet.serde.ParquetHiveSerDe" }
    dynamic "columns" {
      for_each = [["vintage", "int"], ["loans", "bigint"], ["mean_pd", "double"], ["loss_proxy", "double"]]
      content {
        name = columns.value[0]
        type = columns.value[1]
      }
    }
  }
}
output "job" {
  value = {
    bucket   = aws_s3_bucket.run.id, role = "arn:aws:iam::${data.aws_caller_identity.current.account_id}:role/CreditStressSpark", app = aws_emrserverless_application.spark.id,
    database = aws_glue_catalog_database.results.name
  }
}
