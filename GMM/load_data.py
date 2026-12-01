from html.parser import HTMLParser
import os
import shutil
import sys
import tarfile
import requests
class _DriveFormParser(HTMLParser):
    """Extract the download form action and hidden inputs from Google Drive's warning page."""
    def __init__(self):
        super().__init__()
        self.in_download_form = False
        self.action = None
        self.params = {}
    def handle_starttag(self, tag, attrs):
        attr_map = dict(attrs)
        if tag == 'form' and attr_map.get('id') == 'download-form':
            self.in_download_form = True
            self.action = attr_map.get('action')
        elif self.in_download_form and tag == 'input' and attr_map.get('type') == 'hidden':
            name = attr_map.get('name')
            if name:
                self.params[name] = attr_map.get('value', '')
    def handle_endtag(self, tag):
        if tag == 'form' and self.in_download_form:
            self.in_download_form = False
def resolve_gdrive_download(session, file_id):
    """Return a streaming response for a Google Drive file, handling virus-scan prompts."""
    url = f'https://drive.google.com/uc?export=download&id={file_id}'
    response = session.get(url, stream=True)
    response.raise_for_status()
    if 'text/html' in response.headers.get('content-type', ''):
        parser = _DriveFormParser()
        parser.feed(response.text)
        response.close()
        if not parser.action or not parser.params:
            raise RuntimeError(
                'Could not find Google Drive download confirmation form. '
                'The file may be unavailable or rate-limited.'
            )
        response = session.get(parser.action, params=parser.params, stream=True)
        response.raise_for_status()
    return response
def download_gdrive_file(file_id, filename):
    os.makedirs(os.path.dirname(filename) or '.', exist_ok=True)
    with requests.Session() as session:
        response = resolve_gdrive_download(session, file_id)
        if 'text/html' in response.headers.get('content-type', ''):
            response.close()
            raise RuntimeError('Google Drive returned an HTML page instead of the dataset archive.')

        total = response.headers.get('content-length')
        with open(filename, 'wb') as f:
            if total is None:
                f.write(response.content)
            else:
                downloaded = 0
                total = int(total)
                for data in response.iter_content(chunk_size=max(int(total / 1000), 1024 * 1024)):
                    downloaded += len(data)
                    f.write(data)
                    completed = int(50 * downloaded / total)
                    sys.stdout.write('\r[{}{}]'.format(
                        '█' * completed, '.' * (50 - completed)))
                    sys.stdout.flush()
    sys.stdout.write('\n')
def main():
    file_id = '1MxCUvKxejnwWnoZ-KoCyMCXo3TLhRuTo'
    archive_path = 'data/viton_resize.tar.gz'

    print('[*] Downloading data...')
    download_gdrive_file(file_id, archive_path)

    with tarfile.open(archive_path) as tar:
        tar.extractall(path='data/')
    shutil.move('data/viton_resize/test/', 'data/test/')
    shutil.move('data/viton_resize/train/', 'data/train/')
    os.rmdir('data/viton_resize/')
    os.remove(archive_path)


if __name__ == '__main__':
    main()