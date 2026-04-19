import uuid
from io import BytesIO
from typing import Optional

import boto3
from botocore.exceptions import ClientError
from PIL import Image

from ..settings.logger import get_logger

logger = get_logger(__name__)


class S3Client:
    def __init__(
        self,
        bucket: str,
        access_key: str,
        secret_key: str,
        region: str,
        endpoint_url: Optional[str] = None,
    ) -> None:
        self.bucket = bucket
        self._client = boto3.client(
            "s3",
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name=region,
            endpoint_url=endpoint_url or None,
        )
        self._ensure_bucket()

    def _ensure_bucket(self) -> None:
        try:
            self._client.head_bucket(Bucket=self.bucket)
        except ClientError as e:
            code = e.response["Error"]["Code"]
            if code in ("404", "NoSuchBucket"):
                self._client.create_bucket(Bucket=self.bucket)
                logger.info("S3: bucket '%s' created", self.bucket)
            else:
                raise

    def upload_image(self, image: Image.Image, prefix: str = "pictures") -> str:
        """Upload a PIL image as PNG. Returns the S3 key."""
        buf = BytesIO()
        image.save(buf, format="PNG")
        buf.seek(0)
        key = f"{prefix}/{uuid.uuid4().hex}.png"
        self._client.put_object(Bucket=self.bucket, Key=key, Body=buf, ContentType="image/png")
        logger.debug("S3: uploaded %s", key)
        return key
