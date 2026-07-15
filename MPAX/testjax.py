import os
import site
# site_packages_path = site.getsitepackages()[0]
# os.environ["LD_LIBRARY_PATH"] = os.environ.get("LD_LIBRARY_PATH", "") + ":" + \
#     os.path.join(site_packages_path, "nvidia/cusparse/lib") + ":" + \
#     os.path.join(site_packages_path, "nvidia/cudnn/lib")
import jax
print(jax.devices())