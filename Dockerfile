# OoDIS benchmark suite: scoring programs + validation on the public labels.
#
# Build:  docker build -t oodis .
# Run:    docker run --rm oodis
#         (constructed cases with a known score; CPU only, about 2 minutes)
# With predictions of a real method for the 100 FS Lost & Found validation
# images (docker/README.md explains how to make those of UGainS):
#         docker run --rm -v <predictions>:/predictions:ro oodis
FROM python:3.11-slim

RUN pip install --no-cache-dir \
        numpy==1.26.4 pillow==10.4.0 matplotlib==3.8.4 pycocotools==2.0.7

# Reference implementation, used only to cross-check the bundled evaluator.
RUN pip install --no-cache-dir --no-deps cityscapesscripts==2.2.2 \
    && pip install --no-cache-dir appdirs==1.4.4 tqdm==4.66.5 pyquaternion==0.9.9

# Public instance labels of the 100 FS Lost & Found validation images (0.7 MB).
RUN mkdir -p /data
ADD --chmod=644 https://omnomnom.vision.rwth-aachen.de/data/ugains/fs_lost_found_instance.zip /data/fs_lost_found_instance.zip

COPY . /opt/oodis
RUN useradd --create-home demo
USER demo
WORKDIR /home/demo
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
CMD ["/opt/oodis/docker/run_demo.sh"]
