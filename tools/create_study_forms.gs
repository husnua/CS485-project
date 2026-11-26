// Upload CS485-portreler.zip to My Drive, then run createStudyDrafts in Apps Script.
function createStudyDrafts() {
  const lock = LockService.getUserLock();
  lock.waitLock(10000);
  try {
    const archives = DriveApp.getFilesByName('CS485-portreler.zip');
    if (!archives.hasNext()) throw Error('Drive içinde CS485-portreler.zip bulunamadı.');
    const archive = archives.next();
    if (archives.hasNext()) throw Error('Drive içinde aynı adlı birden fazla ZIP bulunuyor.');
    const files = new Map(Utilities.unzip(archive.getBlob().setContentType('application/zip'))
      .map(blob => [blob.getName(), blob]));
    const props = PropertiesService.getUserProperties();
    for (const version of ['A', 'B']) {
      const prefix = archive.getId() + '.' + version;
      const folder = version + '/';
      const rows = Utilities.parseCsv(files.get(folder + 'questions.csv').getDataAsString('UTF-8'))
        .slice(1).filter(row => row[0]);
      const intro = files.get(folder + 'intro.txt').getDataAsString('UTF-8').trim();
      const [title, description] = intro.split(/\r?\n\s*\r?\n/);
      if (rows.length !== 20) throw Error(version + ' için 20 soru bekleniyor.');
      const saved = props.getProperty(prefix);
      const form = saved ? FormApp.openById(saved) : FormApp.create(title + ' (' + version + ')', false);
      if (!saved) props.setProperty(prefix, form.getId());
      console.log(version + ' düzenleme bağlantısı: ' + form.getEditUrl());
      let done = Number(props.getProperty(prefix + '.done') || 0);
      if (done === rows.length) continue;
      form.setDescription(description).setCollectEmail(false).setShuffleQuestions(false);
      const existing = form.getItems();
      for (; done < rows.length; done++) {
        const [id, question, choices] = rows[done];
        const image = files.get(folder + id + '.png');
        if (!image) throw Error(id + ' görseli bulunamadı.');
        const offset = 2 * done;
        const portrait = existing[offset] ? existing[offset].asImageItem() : form.addImageItem();
        portrait.setImage(image.setContentType('image/png')).setTitle(id);
        const response = existing[offset + 1] ? existing[offset + 1].asMultipleChoiceItem() : form.addMultipleChoiceItem();
        response.setTitle(id + ' — ' + question).setChoiceValues(choices.split(' / ')).setRequired(true);
        props.setProperty(prefix + '.done', String(done + 1));
      }
    }
  } finally {
    lock.releaseLock();
  }
}
