// Share in-flight metadata requests across lazy section mounts.
const requests = new Map();
export function getJSON(path) {
  if (!requests.has(path)) {
    const request = fetch(path).then(response => {
      if (!response.ok) throw new Error(`${path}: ${response.status}`);
      return response.json();
    }).catch(error => { requests.delete(path); throw error; });
    requests.set(path, request);
  }
  return requests.get(path);
}
