#!/usr/bin/env python
# coding: utf-8
#
# @author : haijun.li@ttu.edu
# @created : 2021/4/9, 10:31
#
#


import logging
from xml.dom.minidom import parseString

import requests
from requests.adapters import HTTPAdapter
from requests.auth import HTTPBasicAuth
from urllib3.util import Retry

logger = logging.getLogger(__name__)

ESA_URL = "https://apihub.copernicus.eu/apihub/search"


def http_query(url, username, pwd):
    retry_strategy = Retry(
        total=30,
        status_forcelist=[429, 500, 502, 503, 504],
        method_whitelist=["HEAD", "GET", "OPTIONS"]
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    http = requests.Session()
    http.mount("https://", adapter)
    http.mount("http://", adapter)

    r = http.get(url, timeout=60, auth=HTTPBasicAuth(username, pwd))

    return r.text


def is_safe_released_on_esa(safe_tile, username="", pwd=""):
    """ query for s2 tile on ESA via HTTP """
    # query = "S2A_MSIL2A_20190509T023551_N0212_R089_T51TYN_20190515T163551.SAFE"
    url = "%s?q=%s" % (ESA_URL, safe_tile)
    xml = http_query(url, username, pwd)
    # logger.info(xml)
    dom = parseString(xml)
    items = dom.getElementsByTagName('opensearch:totalResults')
    cnt = items[0].firstChild.nodeValue
    is_found = int(cnt) > 0
    logger.info("%s found on ESA: %s, cnt: %s" % (safe_tile, is_found, cnt))
    return is_found, cnt


def main():
    tile = "S2A_MSIL2A_20190509T023551_N0212_R089_T51TYN_20190515T163551.SAFE"
    is_found, cnt = is_safe_released_on_esa(tile)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.exception(e)
        exit(-1)
